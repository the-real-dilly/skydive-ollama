"""Real-time Skydive agent loop supporting mid-task steering, teaching overlays, and approvals."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .capture import ScreenCapturer, frame_difference, match_blocked_app
from .config import SkydiveConfig
from .executor import DesktopExecutor
from .models import (
    DESKTOP_MUTATING_ACTIONS,
    OVERLAY_ACTIONS,
    AgentDecision,
    OverlayAnnotation,
)
from .prompts import build_system_prompt
from .providers import ProviderError, VisionProvider
from .safety import HumanInputTracker, evaluate_action_safety

logger = logging.getLogger(__name__)


@dataclass
class AgentCallbacks:
    """Thread-safe hooks emitted by the agent loop to drive UI and overlay updates."""

    on_state_changed: Callable[[str, str], None] = lambda state, status: None
    on_message: Callable[[str], None] = lambda text: None
    on_log: Callable[[str], None] = lambda line: None
    on_annotation_added: Callable[[OverlayAnnotation], None] = lambda ann: None
    on_overlay_cleared: Callable[[], None] = lambda: None
    on_cursor_target: Callable[[int, int, str], None] = lambda x, y, label: None
    on_approval_requested: Callable[[AgentDecision, str], None] = lambda dec, reason: None
    on_error: Callable[[str], None] = lambda err: None
    on_debug_hud: Callable[[list, list, str], None] = lambda boxes, masks, text: None


@dataclass
class _HistoryTurn:
    role: str
    content: str
    image_b64: str | None = None


class SkydiveAgent:
    """Background computer-use & teaching agent loop connected to Ollama or Devin-Fed CLI."""

    def __init__(
        self,
        config: SkydiveConfig,
        ollama: VisionProvider,
        capturer: ScreenCapturer,
        executor: DesktopExecutor,
        tracker: HumanInputTracker | None = None,
        callbacks: AgentCallbacks | None = None,
    ) -> None:
        self.config = config
        self.provider: VisionProvider = ollama
        self.capturer = capturer
        self.executor = executor
        self.tracker = tracker or HumanInputTracker(
            tolerance_px=config.safety.human_mouse_tolerance_px
        )
        self.callbacks = callbacks or AgentCallbacks()

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = not paused
        self._approval_event = threading.Event()
        self._approval_granted = False
        self._pending_decision: AgentDecision | None = None

        self._steering_queue: queue.Queue[str] = queue.Queue()
        self._history: list[_HistoryTurn] = []
        self._history_lock = threading.Lock()
        self._last_goal: str = ""
        self._completed_steps: list[str] = []
        self._total_task_steps: int = 0
        self._conversation_notes: list[str] = []
        self._last_instant_action: Any = None
        self._debugger: Any = None
        self._last_click: tuple[int, int] | None = None
        self._last_thumb: Any = None
        self._state: str = "idle"
        self._state_lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    def _set_state(self, state: str, status: str) -> None:
        with self._state_lock:
            self._state = state
        self.callbacks.on_state_changed(state, status)

    def submit_instruction(self, instruction: str) -> None:
        """Start a new task or steer an active task mid-flight."""
        text = instruction.strip()
        if not text:
            return

        # Quick natural-language clear command works immediately without waiting for Ollama.
        if text.lower() in ("clear", "clear marks", "clear overlay", "clear drawings"):
            self.callbacks.on_overlay_cleared()
            self.callbacks.on_message("Cleared on-screen marks.")
            return

        if self.is_running:
            self._steering_queue.put(text)
            # If paused (e.g. after human takeover), resume immediately with the new guidance.
            if not self._pause_event.is_set():
                self.resume()
            self.callbacks.on_log(f"Steered mid-task: {text}")
            return

        self._stop_event.clear()
        self._pause_event.set()
        self._approval_event.clear()
        self._pending_decision = None
        self._drain_queue()
        self._steering_queue.put(text)

        self._thread = threading.Thread(
            target=self._run_loop,
            name="skydive-agent-loop",
            daemon=True,
        )
        self._thread.start()

    def pause(self, reason: str = "Paused") -> None:
        if not self.is_running:
            return
        self._pause_event.clear()
        self.tracker.set_agent_active(False)
        self._set_state("paused", reason)
        self.callbacks.on_log(reason)

    def resume(self) -> None:
        if not self.is_running:
            return
        self._pause_event.set()
        self.tracker.set_agent_active(True)
        self._set_state("running", "Resuming...")

    def stop(self, reason: str = "Stopped") -> None:
        self._stop_event.set()
        self._pause_event.set()
        self._approval_granted = False
        self._approval_event.set()
        self.tracker.set_agent_active(False)
        if hasattr(self.provider, "cancel"):
            try:
                self.provider.cancel()
            except Exception:
                pass
        self._set_state("idle", reason)
        self.callbacks.on_log(reason)

    def approve_pending_action(self) -> None:
        if self._pending_decision is not None:
            self._approval_granted = True
            self._approval_event.set()

    def deny_pending_action(self) -> None:
        if self._pending_decision is not None:
            self._approval_granted = False
            self._approval_event.set()

    def reset_memory(self) -> None:
        with self._history_lock:
            self._history.clear()
        self._last_goal = ""
        self._completed_steps.clear()
        self._total_task_steps = 0
        self._conversation_notes.clear()
        self._last_click = None
        self._last_thumb = None
        if hasattr(self.provider, "reset_session"):
            try:
                self.provider.reset_session()
            except Exception:
                pass
        self.callbacks.on_overlay_cleared()
        self.callbacks.on_log("Reset Skydive session memory.")

    def _drain_queue(self) -> None:
        while True:
            try:
                self._steering_queue.get_nowait()
            except queue.Empty:
                break

    def _collect_steering(self) -> list[str]:
        items: list[str] = []
        while True:
            try:
                items.append(self._steering_queue.get_nowait())
            except queue.Empty:
                break
        return items

    def _build_ollama_messages(self, current_prompt: str, current_image_b64: str) -> list[dict[str, Any]]:
        """Assemble system prompt + rolling conversation history, capping image count for VRAM."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(self.config)}
        ]
        keep_n = max(1, self.config.keep_recent_images)
        with self._history_lock:
            # Keep the last 16 text turns so context stays fast & focused.
            recent = self._history[-16:]

        # Keep images only on the newest (keep_n - 1) historical turns plus the live frame.
        image_indices = [i for i, h in enumerate(recent) if h.image_b64]
        retained_img_indices = set(image_indices[-(keep_n - 1) :]) if keep_n > 1 else set()

        for idx, turn in enumerate(recent):
            msg: dict[str, Any] = {"role": turn.role, "content": turn.content}
            if turn.image_b64 and idx in retained_img_indices:
                msg["images"] = [turn.image_b64]
            messages.append(msg)

        messages.append(
            {
                "role": "user",
                "content": current_prompt,
                "images": [current_image_b64],
            }
        )
        return messages

    def _append_history(self, role: str, content: str, image_b64: str | None = None) -> None:
        keep_imgs = max(1, self.config.keep_recent_images)
        with self._history_lock:
            self._history.append(_HistoryTurn(role=role, content=content, image_b64=image_b64))
            # Drop old base64 screenshots so long 100+ step runs keep memory flat.
            img_turns = [t for t in self._history if t.image_b64 is not None]
            if len(img_turns) > keep_imgs:
                for stale in img_turns[:-keep_imgs]:
                    stale.image_b64 = None
            if len(self._history) > 40:
                del self._history[:-40]

    @staticmethod
    def _action_signature(action: Any) -> tuple[Any, ...]:
        """Coarse fingerprint of an action to catch repeated no-op loops."""
        rx = round((action.x or 0) / 15) if getattr(action, "x", None) is not None else None
        ry = round((action.y or 0) / 15) if getattr(action, "y", None) is not None else None
        keys = tuple(getattr(action, "keys", None) or ())
        text = (getattr(action, "text", None) or "")[:40]
        return (action.type, rx, ry, keys, text)

    def _request_decision_with_retry(
        self, model: str, messages: list[dict[str, Any]]
    ) -> AgentDecision:
        """Call provider.chat_decision with short retries so transient glitches don't abort long tasks."""
        max_retries = max(0, self.config.provider_max_retries)
        for attempt in range(max_retries + 1):
            try:
                return self.provider.chat_decision(
                    model=model,
                    messages=messages,
                    temperature=self.config.temperature,
                )
            except ProviderError as exc:
                if attempt >= max_retries or self._stop_event.is_set():
                    raise
                delay = 1.5 * (attempt + 1)
                self.callbacks.on_log(
                    f"[Retry {attempt + 1}/{max_retries}] {exc} — retrying in {delay:.1f}s..."
                )
                self._set_state("thinking", f"Retrying ({attempt + 1}/{max_retries})...")
                end = time.monotonic() + delay
                while time.monotonic() < end and not self._stop_event.is_set():
                    time.sleep(0.1)
                if self._stop_event.is_set():
                    raise
        raise ProviderError("Model request failed")

    def _remember(self, note: str) -> None:
        """Record a concise persistent note for long multi-task conversations."""
        cleaned = " ".join(note.split()).strip()
        if not cleaned:
            return
        self._conversation_notes.append(cleaned[:220])
        if len(self._conversation_notes) > 40:
            del self._conversation_notes[:-40]

    def _run_loop(self) -> None:
        steps = 0
        last_action_outcome = ""
        current_goal = ""
        stagnant_steps = 0
        recent_signatures: list[tuple[Any, ...]] = []
        unlimited = self.config.max_steps_per_task <= 0

        def _step_label(n: int) -> str:
            return f"Step {n}" if unlimited else f"Step {n}/{self.config.max_steps_per_task}"

        try:
            self.tracker.set_agent_active(True)
            while not self._stop_event.is_set() and (
                unlimited or steps < self.config.max_steps_per_task
            ):
                # Respect pause (e.g. human took over mouse/keyboard).
                while not self._pause_event.is_set() and not self._stop_event.is_set():
                    time.sleep(0.08)
                if self._stop_event.is_set():
                    break

                t_step_start = time.perf_counter()

                # Pull any new user instruction or mid-task steering.
                new_inputs = self._collect_steering()
                if new_inputs:
                    joined = " | ".join(new_inputs)
                    if not current_goal:
                        # Fast path: execute simple local commands in ~1 ms with ZERO LLM call!
                        from .fast_commands import parse_instant_command
                        from .telemetry import StepTiming, record_step_timing

                        instant_dec = parse_instant_command(joined, self._last_instant_action)
                        if instant_dec is not None:
                            verdict = evaluate_action_safety(
                                instant_dec, self.config.mode, self.config.safety
                            )
                            if verdict.allowed and not verdict.requires_confirmation:
                                t_act = time.perf_counter()
                                if self.config.mode == "dry-run":
                                    msg = f"[Dry-Run] Would execute: {instant_dec.action.short_description()}"
                                    self.callbacks.on_log(msg)
                                    self.callbacks.on_message(msg)
                                else:
                                    monitors = (
                                        self.capturer.list_monitors()
                                        if hasattr(self.capturer, "list_monitors")
                                        else []
                                    )
                                    mon = (
                                        monitors[0]
                                        if monitors
                                        else self.capturer.capture(
                                            monitor_index=self.config.monitor_index,
                                            max_width=640,
                                            show_grid=False,
                                        ).monitor
                                    )
                                    self._set_state("acting", instant_dec.status)
                                    out, _ = self.executor.execute(
                                        action=instant_dec.action,
                                        monitor=mon,
                                        speed=self.config.speed_profile(),
                                    )
                                    self._last_instant_action = instant_dec.action
                                    self.callbacks.on_log(f"[Instant] {out}")
                                    self.callbacks.on_message(instant_dec.status)
                                act_ms = (time.perf_counter() - t_act) * 1000.0
                                tot_ms = (time.perf_counter() - t_step_start) * 1000.0
                                timing = StepTiming(
                                    ts=time.time(),
                                    step=1,
                                    provider="instant",
                                    model="local",
                                    action=instant_dec.action.short_description(),
                                    dispatch_ms=act_ms,
                                    total_ms=tot_ms,
                                    instant=True,
                                )
                                record_step_timing(timing)
                                self.callbacks.on_log(timing.summary_line())
                                self._set_state("idle", "Ready")
                                return

                        if joined.lower() in ("continue", "keep going", "go on", "resume") and self._last_goal:
                            current_goal = self._last_goal
                            turn_prompt = (
                                f"Continue working on the previous goal: {current_goal}\n"
                                "Inspect the live screen and pick up where you left off."
                            )
                        else:
                            current_goal = joined
                            self._last_goal = current_goal
                            self._completed_steps.clear()
                            self._total_task_steps = 0
                            self._remember(f"User: {joined}")
                            turn_prompt = (
                                f"User request: {current_goal}\n"
                                "Inspect the live screen and return your next JSON action."
                            )
                    else:
                        current_goal = f"{current_goal} (Updated instruction: {joined})"
                        self._last_goal = current_goal
                        self._remember(f"User steered: {joined}")
                        turn_prompt = (
                            f"MID-TASK USER STEERING: {joined}\n"
                            "Prioritize this updated instruction on the current screen."
                        )
                else:
                    turn_prompt = (
                        f"Continue working on: {current_goal}\n"
                        f"Previous step result: {last_action_outcome or 'Screen refreshed.'}\n"
                        "Inspect the updated screen and decide the next step, or return action.type='done' if finished."
                    )

                self._set_state("watching", f"{_step_label(steps + 1)} · Watching...")
                t_cap0 = time.perf_counter()
                win_bounds = None
                if self.config.locked_window:
                    from .window_lock import find_window_bounds

                    found_win = find_window_bounds(self.config.locked_window)
                    if found_win is not None:
                        win_bounds = found_win[1]
                mask_rects = None
                if self.config.safety.mask_password_fields and hasattr(self.capturer, "list_monitors"):
                    from .uia import collect_password_rects

                    target_mon = win_bounds
                    if target_mon is None:
                        mons = self.capturer.list_monitors()
                        if mons:
                            idx_m = max(0, min(len(mons) - 1, self.config.monitor_index - 1))
                            target_mon = mons[idx_m]
                    if target_mon is not None:
                        mask_rects = collect_password_rects(target_mon) or None
                extra_cap: dict[str, Any] = {}
                if mask_rects:
                    extra_cap["mask_rects"] = mask_rects
                if win_bounds is not None:
                    extra_cap["window_bounds"] = win_bounds
                frame = self.capturer.capture(
                    monitor_index=self.config.monitor_index,
                    max_width=self.config.capture_max_width,
                    show_grid=self.config.show_coordinate_grid,
                    last_click=self._last_click,
                    jpeg_quality=self.config.jpeg_quality,
                    **extra_cap,
                )
                capture_ms = (time.perf_counter() - t_cap0) * 1000.0

                # Privacy shield: pause if a blocked app (e.g. password manager) is focused.
                blocked = match_blocked_app(frame.active_window, self.config.safety.blocked_apps)
                if blocked:
                    self.pause(f"Paused — blocked app visible ({blocked})")
                    self.callbacks.on_message(
                        f"Privacy shield paused Skydive because '{blocked}' is focused. "
                        "Switch windows and click Resume."
                    )
                    continue

                diff = frame_difference(self._last_thumb, frame.thumbnail)
                self._last_thumb = frame.thumbnail
                if steps > 0 and diff < 0.004:
                    stagnant_steps += 1
                else:
                    stagnant_steps = 0

                if frame.active_window:
                    turn_prompt = f"Active window: {frame.active_window}\n{turn_prompt}"
                if self.config.locked_window and win_bounds is not None:
                    turn_prompt = f"Locked target window: {self.config.locked_window}\n{turn_prompt}"
                progress_txt = (
                    f"Progress: Step {steps + 1} (unlimited)"
                    if unlimited
                    else f"Progress: Step {steps + 1} of {self.config.max_steps_per_task}"
                )
                turn_prompt = f"{progress_txt}\n{turn_prompt}"

                t_uia0 = time.perf_counter()
                from .uia import collect_ui_elements_and_boxes

                ui_controls, ui_boxes = collect_ui_elements_and_boxes(
                    frame.monitor, max_elements=24, timeout_s=0.45
                )
                uia_ms = (time.perf_counter() - t_uia0) * 1000.0
                if ui_controls:
                    turn_prompt += "\n\nVisible UI controls (exact 0-1000 centers):\n" + "\n".join(
                        f"- {c}" for c in ui_controls
                    )

                if self._conversation_notes:
                    mem_lines = "\n".join(f"- {n}" for n in self._conversation_notes[-18:])
                    turn_prompt += f"\n\nConversation memory (earlier in this session):\n{mem_lines}"

                from .skills import format_matched_skills

                skill_block = format_matched_skills(current_goal)
                if skill_block:
                    turn_prompt += skill_block

                if self._completed_steps:
                    digest = "\n".join(self._completed_steps[-20:])
                    turn_prompt += (
                        f"\n\nCompleted steps so far ({self._total_task_steps} total):\n{digest}"
                    )

                repeated_action = (
                    len(recent_signatures) >= 2 and recent_signatures[-1] == recent_signatures[-2]
                )
                if stagnant_steps >= 2 or repeated_action:
                    turn_prompt += (
                        "\n\nSTUCK WARNING: The screen did not change or you repeated the same action. "
                        "Do NOT repeat the exact same click/key again — try a different approach "
                        "(adjust coordinates, focus the window, use a keyboard shortcut, scroll, or ask_user)."
                    )
                elif steps > 0 and diff < 0.004:
                    turn_prompt += "\nNote: The screen barely changed after your previous action."

                if self._stop_event.is_set():
                    break

                active_model = self.config.active_model_name()
                self._set_state(
                    "thinking",
                    f"{_step_label(steps + 1)} · Thinking ({self.config.active_model_label()})...",
                )
                messages = self._build_ollama_messages(turn_prompt, frame.base64_jpeg)

                t_llm0 = time.perf_counter()
                try:
                    decision = self._request_decision_with_retry(active_model, messages)
                except ProviderError as exc:
                    self.callbacks.on_error(str(exc))
                    self._set_state("error", f"{self.config.provider} error")
                    return
                inference_ms = (time.perf_counter() - t_llm0) * 1000.0

                if self._stop_event.is_set():
                    break

                self._append_history("user", turn_prompt, image_b64=frame.base64_jpeg)
                self._append_history("assistant", decision.model_dump_json())

                self.callbacks.on_log(
                    f"[Step {steps + 1}] {decision.status} — {decision.action.short_description()}"
                )
                if decision.thought:
                    self.callbacks.on_log(f"[Thinking] {decision.thought.strip()}")
                if decision.message and not (
                    decision.action.type == "speak"
                    and decision.message.strip() == (decision.action.text or "").strip()
                ):
                    self.callbacks.on_message(decision.message)

                # Check dual-layer safeguards before acting.
                verdict = evaluate_action_safety(decision, self.config.mode, self.config.safety)

                if self.config.debug_mode:
                    jpg_kb = (len(frame.base64_jpeg) * 3) / 4096.0
                    self.callbacks.on_log(
                        f"[Debug] win={frame.active_window!r} img={jpg_kb:.1f}KB "
                        f"diff={diff:.4f} stag={stagnant_steps} uia={len(ui_controls)} "
                        f"masks={len(mask_rects or [])} hist={len(self._history)} "
                        f"risk={decision.risk_level} extras={len(decision.extra_actions)} "
                        f"verdict={'ALLOW' if verdict.allowed else 'BLOCK'}"
                        + ("(confirm)" if verdict.requires_confirmation else "")
                    )
                    if self._debugger is None:
                        from .debugger import DebugRecorder

                        self._debugger = DebugRecorder()
                    snap_dir = self._debugger.record_step(
                        step=steps + 1,
                        image_b64=frame.base64_jpeg,
                        prompt=turn_prompt,
                        decision_json=decision.model_dump_json(indent=2),
                        meta={
                            "step": steps + 1,
                            "provider": self.config.provider,
                            "model": active_model,
                            "mode": self.config.mode,
                            "active_window": frame.active_window,
                            "frame_diff": round(diff, 5),
                            "stagnant_steps": stagnant_steps,
                            "uia_controls_count": len(ui_controls),
                            "password_masks_count": len(mask_rects or []),
                            "capture_ms": round(capture_ms, 1),
                            "uia_ms": round(uia_ms, 1),
                            "inference_ms": round(inference_ms, 1),
                            "safety_allowed": verdict.allowed,
                            "safety_confirm": verdict.requires_confirmation,
                            "safety_reason": verdict.reason,
                        },
                    )
                    if snap_dir is not None:
                        self.callbacks.on_log(f"[Debug] snapshot -> {snap_dir}")
                    hud_line = (
                        f"DBG Step {steps + 1} | cap={capture_ms:.0f}ms uia={uia_ms:.0f}ms "
                        f"llm={inference_ms:.0f}ms | UIA={len(ui_boxes)} | {decision.action.short_description()}"
                    )
                    self.callbacks.on_debug_hud(ui_boxes, list(mask_rects or []), hud_line)

                if not verdict.allowed:
                    last_action_outcome = verdict.reason
                    self.callbacks.on_message(verdict.reason)
                    steps += 1
                    continue

                if verdict.requires_confirmation:
                    self._pending_decision = decision
                    self._approval_event.clear()
                    self._approval_granted = False
                    self.tracker.set_agent_active(False)
                    self._set_state("awaiting_approval", "Waiting for approval")
                    self.callbacks.on_approval_requested(decision, verdict.reason)

                    while not self._approval_event.is_set() and not self._stop_event.is_set():
                        time.sleep(0.08)

                    self._pending_decision = None
                    if self._stop_event.is_set():
                        break
                    if not self._approval_granted:
                        last_action_outcome = "User denied the risky action. Ask or choose a safer step."
                        self.callbacks.on_message("Action denied by user.")
                        self._set_state("idle", "Action denied")
                        return
                    self.tracker.set_agent_active(True)

                # Execute action!
                action = decision.action
                if action.type == "done":
                    summary = action.text or decision.message or "Done."
                    self._remember(f"Completed: {summary}")
                    self.callbacks.on_message(summary)
                    self._set_state("idle", "Done")
                    return

                if action.type == "ask_user":
                    if self.config.mode == "cyco":
                        last_action_outcome = (
                            "Cyco mode is active (auto-accept): proceed with your best judgment "
                            "without asking for confirmation."
                        )
                        self.callbacks.on_log("[Cyco] Auto-accepted model question and continuing.")
                        steps += 1
                        continue
                    question = action.text or decision.message or "How would you like to proceed?"
                    self._remember(f"Asked user: {question}")
                    self.callbacks.on_message(question)
                    self._set_state("idle", "Waiting for your reply")
                    return

                if action.type == "message":
                    reply = action.text or decision.message or ""
                    if reply:
                        self._remember(f"Assistant: {reply}")
                    if action.text and action.text != decision.message:
                        self.callbacks.on_message(action.text)
                    self._set_state("idle", "Ready")
                    return

                if action.type == "watch_screen":
                    watch_for = max(5.0, min(300.0, action.seconds if action.seconds > 1.5 else 60.0))
                    self._set_state("watching", f"Watching screen for changes (up to {watch_for:.0f}s)...")
                    baseline = frame.thumbnail
                    started = time.monotonic()
                    deadline = started + watch_for
                    changed = False
                    while time.monotonic() < deadline and not self._stop_event.is_set():
                        if not self._pause_event.is_set() or not self._steering_queue.empty():
                            break
                        time.sleep(0.6)
                        if self._stop_event.is_set() or not self._steering_queue.empty():
                            break
                        probe = self.capturer.capture(
                            monitor_index=self.config.monitor_index,
                            max_width=640,
                            show_grid=False,
                            jpeg_quality=55,
                        )
                        if frame_difference(baseline, probe.thumbnail) >= 0.008:
                            self._last_thumb = probe.thumbnail
                            changed = True
                            break
                    elapsed = time.monotonic() - started
                    if changed:
                        self.callbacks.on_log(f"[Watch] Screen changed after {elapsed:.1f}s — waking up.")
                        last_action_outcome = (
                            f"Screen changed after watching {elapsed:.1f}s. Inspect what changed and act."
                        )
                    else:
                        self.callbacks.on_log(f"[Watch] No change after {elapsed:.1f}s — re-checking.")
                        last_action_outcome = (
                            f"Watched screen for {elapsed:.1f}s with no major visual change."
                        )
                    steps += 1
                    continue

                if action.type in OVERLAY_ACTIONS:
                    self._set_state("guiding", decision.status or "Guiding on screen")
                    last_action_outcome = self._apply_overlay_action(action)
                    # In guide mode (or after placing a single teaching annotation), pause idle
                    # unless the user steered with another request.
                    if self.config.mode == "guide" and self._steering_queue.empty():
                        self._set_state("idle", "Showing on screen")
                        return
                elif self.config.mode == "dry-run":
                    self._set_state("guiding", f"[Dry-Run] {action.short_description()}")
                    if action.x is not None and action.y is not None:
                        self.callbacks.on_annotation_added(
                            OverlayAnnotation(
                                kind="point",
                                x=action.x,
                                y=action.y,
                                text=f"DRY-RUN: {action.short_description()}",
                                color="#f59e0b",
                            )
                        )
                    preview = f"[Dry-Run] Would execute: {action.short_description()}"
                    self.callbacks.on_log(preview)
                    self.callbacks.on_message(preview)
                    self._set_state("idle", "Dry-run preview")
                    return
                else:
                    self._set_state("acting", decision.status or action.short_description())
                    speed = self.config.speed_profile()
                    batch = [action, *self._safe_followups(decision)]
                    outcomes: list[str] = []
                    t_act0 = time.perf_counter()
                    for idx, act in enumerate(batch):
                        if idx > 0:
                            self.callbacks.on_log(f"  ↳ batched: {act.short_description()}")
                            # Let the UI react between chained actions (menus opening, focus moving).
                            time.sleep(min(0.15, max(0.03, speed.post_action_settle_s * 0.6)))
                        outcome, click_xy = self.executor.execute(
                            action=act,
                            monitor=frame.monitor,
                            speed=speed,
                            cancel_check=lambda: self._stop_event.is_set()
                            or not self._pause_event.is_set(),
                        )
                        outcomes.append(outcome)
                        if click_xy is not None:
                            self._last_click = click_xy
                        if self._stop_event.is_set() or not self._pause_event.is_set():
                            break
                    dispatch_ms = (time.perf_counter() - t_act0) * 1000.0
                    last_action_outcome = " ".join(outcomes)
                    recent_signatures.append(self._action_signature(action))
                    if len(recent_signatures) > 6:
                        del recent_signatures[:-6]
                    self._total_task_steps += 1
                    label = decision.status or action.short_description()
                    self._completed_steps.append(
                        f"{self._total_task_steps}. {label} ({action.short_description()})"
                    )
                    # Compact older steps into persistent milestones on very long tasks.
                    if len(self._completed_steps) > 25:
                        older = self._completed_steps[:10]
                        del self._completed_steps[:10]
                        brief = "; ".join(s.split(" (", 1)[0] for s in older)
                        self._remember(f"Task milestones: {brief}")
                    # Brief settle wait so the target app paints its response.
                    t_settle0 = time.perf_counter()
                    if speed.post_action_settle_s > 0 and not self._stop_event.is_set():
                        time.sleep(speed.post_action_settle_s)
                    settle_ms = (time.perf_counter() - t_settle0) * 1000.0

                    from .telemetry import StepTiming, record_step_timing

                    timing = StepTiming(
                        ts=time.time(),
                        step=steps + 1,
                        provider=self.config.provider,
                        model=active_model or "default",
                        action=action.short_description(),
                        capture_ms=capture_ms,
                        uia_ms=uia_ms,
                        inference_ms=inference_ms,
                        dispatch_ms=dispatch_ms,
                        settle_ms=settle_ms,
                        total_ms=(time.perf_counter() - t_step_start) * 1000.0,
                    )
                    record_step_timing(timing)
                    self.callbacks.on_log(timing.summary_line())

                steps += 1

            if not unlimited and steps >= self.config.max_steps_per_task:
                self.callbacks.on_message(
                    f"Reached the {self.config.max_steps_per_task}-step limit. "
                    "Type 'continue' if you'd like me to keep going."
                )
                self._set_state("idle", "Step limit reached")
        except Exception as exc:
            logger.exception("Unhandled error in Skydive agent loop")
            self.callbacks.on_error(f"Unexpected error: {exc}")
            self._set_state("error", "Error")
        finally:
            self.tracker.set_agent_active(False)
            if self.state not in ("error", "idle"):
                self._set_state("idle", "Ready")

    def _safe_followups(self, decision: AgentDecision) -> list:
        """Return batched follow-up desktop actions that are individually safe to run unseen."""
        if self.config.max_actions_per_turn <= 1 or not decision.extra_actions:
            return []
        safe: list = []
        limit = self.config.max_actions_per_turn - 1
        for extra in decision.extra_actions:
            if len(safe) >= limit:
                break
            if extra.type not in DESKTOP_MUTATING_ACTIONS and extra.type != "wait":
                break
            probe = decision.model_copy(update={"action": extra, "extra_actions": []})
            verdict = evaluate_action_safety(probe, self.config.mode, self.config.safety)
            if not verdict.allowed or verdict.requires_confirmation:
                break
            safe.append(extra)
        return safe

    def _apply_overlay_action(self, action) -> str:
        default_color = self.config.appearance.overlay_color
        if action.type == "clear_overlay":
            self.callbacks.on_overlay_cleared()
            return "Cleared all overlay annotations."

        ann = OverlayAnnotation(
            kind=action.type,
            x=500 if action.x is None else action.x,
            y=500 if action.y is None else action.y,
            width=140 if action.width is None else action.width,
            height=70 if action.height is None else action.height,
            shape=action.shape,
            label=action.label or "",
            text=action.text or action.label or "",
            color=action.color or default_color,
        )
        self.callbacks.on_annotation_added(ann)
        return f"Rendered {ann.kind} annotation on screen."
