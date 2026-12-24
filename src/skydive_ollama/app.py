"""Main PySide6 desktop application wiring together Panel, Overlay, Agent, Voice, and Safety."""

from __future__ import annotations

import logging
import sys

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from . import __version__
from .agent import AgentCallbacks, SkydiveAgent
from .capture import ScreenCapturer
from .config import SkydiveConfig
from .executor import DesktopExecutor
from .models import MonitorBounds, OverlayAnnotation
from .providers import VisionProvider, create_provider
from .safety import GlobalInputMonitor, HumanInputTracker
from .ui.overlay import ScreenOverlayWindow
from .ui.panel import SkydivePanel
from .ui.settings_dialog import SettingsDialog
from .voice import LocalVoiceListener

logger = logging.getLogger(__name__)


class _UiBridge(QObject):
    """Thread-safe Qt signal bridge from background agent/voice/hook threads into the GUI thread."""

    state_changed = Signal(str, str)
    message_received = Signal(str)
    log_added = Signal(str)
    annotation_added = Signal(object)
    overlay_cleared = Signal()
    cursor_target = Signal(int, int, str)
    approval_requested = Signal(str, str)
    error_received = Signal(str)
    voice_transcript = Signal(str)
    voice_level = Signal(float)
    voice_status = Signal(str)
    emergency_stop = Signal()
    human_takeover = Signal(str)
    toggle_panel = Signal()
    toggle_mic = Signal()
    update_available = Signal(str, bool)
    debug_hud_updated = Signal(object, object, str)


def _make_tray_icon(accent_hex: str = "#38bdf8") -> QIcon:
    from pathlib import Path

    logo = Path(__file__).parent / "assets" / "stratos.png"
    if logo.exists():
        return QIcon(str(logo))
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#11141c"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(4, 4, 56, 56)
    painter.setBrush(QColor(accent_hex))
    painter.drawEllipse(16, 16, 32, 32)
    painter.end()
    return QIcon(pix)


class SkydiveApplication:
    """Top-level controller coordinating UI windows, model provider, voice listener, and hooks."""

    def __init__(self, config: SkydiveConfig, enable_global_hooks: bool = True) -> None:
        self.config = config
        self.bridge = _UiBridge()
        self.capturer = ScreenCapturer()
        self.monitors = self._detect_monitors()
        self.active_monitor = self._pick_monitor(config.monitor_index)

        self.provider: VisionProvider = create_provider(config)
        self.tracker = HumanInputTracker(
            tolerance_px=config.safety.human_mouse_tolerance_px
        )

        # Voice listener & TTS speech synthesizer (mutually echo-suppressed)
        self.voice = LocalVoiceListener(
            config=config.voice,
            on_transcript=lambda txt: self.bridge.voice_transcript.emit(txt),
            on_stop_phrase=lambda: self.bridge.emergency_stop.emit(),
            on_audio_level=lambda lvl: self.bridge.voice_level.emit(lvl),
            on_status=lambda msg: self.bridge.voice_status.emit(msg),
        )
        from .memory import LongTermMemory
        from .tts import SpeechEngine

        self.memory = LongTermMemory()
        self.speech = SpeechEngine(
            rate=config.voice.tts_rate,
            voice_name=config.voice.tts_voice,
            pitch=config.voice.tts_pitch,
            output_device=config.voice.tts_output_device,
            provider=config.voice.tts_provider,
            elevenlabs_api_key=config.voice.elevenlabs_api_key,
            on_speaking_changed=self.voice.set_suppressed,
        )

        self.executor = DesktopExecutor(
            tracker=self.tracker,
            on_cursor_preview=lambda nx, ny, label: self.bridge.cursor_target.emit(nx, ny, label),
            speech=self.speech,
            memory=self.memory,
        )
        self.agent = SkydiveAgent(
            config=config,
            ollama=self.provider,
            capturer=self.capturer,
            executor=self.executor,
            tracker=self.tracker,
            callbacks=AgentCallbacks(
                on_state_changed=lambda st, txt: self.bridge.state_changed.emit(st, txt),
                on_message=lambda msg: self.bridge.message_received.emit(msg),
                on_log=lambda line: self.bridge.log_added.emit(line),
                on_annotation_added=lambda ann: self.bridge.annotation_added.emit(ann),
                on_overlay_cleared=lambda: self.bridge.overlay_cleared.emit(),
                on_cursor_target=lambda x, y, lbl: self.bridge.cursor_target.emit(x, y, lbl),
                on_approval_requested=lambda dec, reason: self.bridge.approval_requested.emit(
                    dec.action.short_description(), reason
                ),
                on_error=lambda err: self.bridge.error_received.emit(err),
                on_debug_hud=lambda b, m, t: self.bridge.debug_hud_updated.emit(b, m, t),
            ),
        )

        from .scheduler import TaskScheduler

        self.scheduler = TaskScheduler(
            get_tasks=lambda: self.config.scheduled_tasks,
            is_busy=lambda: self.agent.is_running,
            on_trigger=lambda task: (
                self.bridge.log_added.emit(f"[Schedule] Running '{task.name}': {task.prompt}"),
                self.agent.submit_instruction(task.prompt),
            ),
        )

        # Windows
        self.overlay = ScreenOverlayWindow(
            monitor=self.active_monitor,
            accent_color=config.appearance.overlay_color,
            panel_bg=config.appearance.panel_bg,
            panel_text=config.appearance.panel_text,
            show_border_glow=config.appearance.show_screen_border_glow,
        )
        self.panel = SkydivePanel(config=config)
        self._position_panel_top_center()

        # Global input monitor (double-Esc stop, Ctrl+Space panel toggle, human takeover)
        self.input_monitor = GlobalInputMonitor(
            safety=config.safety,
            tracker=self.tracker,
            on_emergency_stop=lambda: self.bridge.emergency_stop.emit(),
            on_human_takeover=lambda src: self.bridge.human_takeover.emit(src),
            on_toggle_panel=lambda: self.bridge.toggle_panel.emit(),
            on_toggle_mic=lambda: self.bridge.toggle_mic.emit(),
        )
        self._enable_global_hooks = enable_global_hooks
        self.tray: QSystemTrayIcon | None = None

        self._wire_signals()

    def _detect_monitors(self) -> list[MonitorBounds]:
        try:
            mons = self.capturer.list_monitors()
            if mons:
                return mons
        except Exception as exc:
            logger.debug("Falling back to Qt screen geometry: %s", exc)
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.geometry()
            return [
                MonitorBounds(
                    index=1,
                    left=geo.left(),
                    top=geo.top(),
                    width=geo.width(),
                    height=geo.height(),
                )
            ]
        return [MonitorBounds(index=1, left=0, top=0, width=1920, height=1080)]

    def _pick_monitor(self, index: int) -> MonitorBounds:
        for m in self.monitors:
            if m.index == index:
                return m
        return self.monitors[0]

    def _position_panel_top_center(self) -> None:
        m = self.active_monitor
        self.panel.adjustSize()
        x = m.left + max(16, (m.width - self.panel.width()) // 2)
        y = m.top + 18
        self.panel.move(x, y)

    def _wire_signals(self) -> None:
        # Agent -> UI
        self.bridge.state_changed.connect(self._on_state_changed)
        self.bridge.message_received.connect(self.panel.show_reply)
        self.bridge.log_added.connect(self.panel.append_log)
        self.bridge.annotation_added.connect(self._on_annotation_added)
        self.bridge.overlay_cleared.connect(self.overlay.clear_annotations)
        self.bridge.cursor_target.connect(self.overlay.show_cursor_target)
        self.bridge.approval_requested.connect(self.panel.show_approval_request)
        self.bridge.error_received.connect(self._on_error)

        # Voice -> UI / Agent
        self.bridge.voice_transcript.connect(self._on_voice_transcript)
        self.bridge.voice_level.connect(self.panel.set_audio_level)
        self.bridge.voice_status.connect(lambda msg: self.panel.append_log(f"[Voice] {msg}"))

        # Global safety hooks -> UI / Agent
        self.bridge.emergency_stop.connect(self._on_emergency_stop)
        self.bridge.human_takeover.connect(self._on_human_takeover)
        self.bridge.toggle_panel.connect(self._toggle_panel_visibility)
        self.bridge.toggle_mic.connect(self._toggle_mic)

        # Panel -> Agent / Overlay
        self.panel.instruction_submitted.connect(self._submit_instruction)
        self.panel.stop_requested.connect(self._on_emergency_stop)
        self.panel.pause_toggled.connect(self._toggle_pause)
        self.panel.mode_changed.connect(self._on_mode_changed)
        self.panel.mic_toggled.connect(self._toggle_mic)
        self.panel.clear_overlay_requested.connect(self.overlay.clear_annotations)
        self.panel.settings_requested.connect(self._open_settings)
        self.panel.approve_requested.connect(self.agent.approve_pending_action)
        self.panel.deny_requested.connect(self.agent.deny_pending_action)
        self.panel.reset_memory_requested.connect(self.agent.reset_memory)
        self.panel.close_requested.connect(QApplication.quit)
        self.panel.update_install_requested.connect(self._install_pending_update)
        self.panel.debug_toggled.connect(self._on_debug_toggled)
        self.bridge.update_available.connect(self.panel.show_update_banner)
        self.bridge.debug_hud_updated.connect(self.overlay.set_debug_hud)
        self.overlay.annotations_changed.connect(self.panel.set_annotation_count)
        self._pending_update_info = None
        self._update_installed = False

    def start(self) -> None:
        self._setup_tray()
        self.overlay.show()
        self.panel.show()
        self.panel.raise_()

        # Check active provider upfront and show clear setup hints if needed.
        ok, status = self.provider.health_check()
        self.panel.append_log(status)
        if not ok:
            if self.config.provider == "ollama":
                self.panel.show_reply(
                    f"{status}\nMake sure Ollama is running (`ollama serve`) and pull a vision model like `ollama pull {self.config.model}`, or pick OpenAI / Devin / Gemini / Anthropic CLI in Settings."
                )
            else:
                self.panel.show_reply(
                    f"{status}\nVerify your CLI login or switch providers in Settings."
                )

        if self._enable_global_hooks:
            self.input_monitor.start()

        import threading

        threading.Thread(target=self.speech.warmup, daemon=True, name="stratos-tts-warmup").start()

        warm = getattr(self.provider, "warmup", None)
        if warm is not None:
            threading.Thread(
                target=lambda: warm(self.config.model), daemon=True, name="stratos-warmup"
            ).start()

        if self.config.updates.enabled and self.config.updates.check_on_startup:
            self._check_updates_async()

        self.scheduler.start()

        voice_ok, voice_msg = self.voice.start()
        self.panel.append_log(f"[Voice] {voice_msg}")
        self.panel.set_mic_state(
            enabled=voice_ok,
            muted=self.voice.is_muted,
            detail=voice_msg,
        )

    def _check_updates_async(self, force: bool = False) -> None:
        """Check for updates in the background; auto-install if configured."""
        import threading
        import time

        from .updater import AutoUpdater

        cfg = self.config

        def work() -> None:
            try:
                with AutoUpdater(cfg.updates, __version__) as updater:
                    if not force and not updater.should_check():
                        return
                    info = updater.check_for_updates(force=force)
                    cfg.updates.last_checked_at = time.time()
                    msg = info.summary_line
                    if info.available and cfg.updates.auto_install:
                        res = updater.install_update(info)
                        msg = res.message + (" Restart STRATOS to apply." if res.success else "")
                        if res.success:
                            self._pending_update_info = info
                            self._update_installed = True
                            if info.commit_sha and info.tag_name == "main":
                                cfg.updates.installed_commit = info.commit_sha
                            self.bridge.update_available.emit(
                                f"Updated to v{info.latest_version} — click Restart Now to apply.",
                                True,
                            )
                    elif info.available:
                        self._pending_update_info = info
                        self._update_installed = False
                        self.bridge.update_available.emit(info.summary_line, False)
                        msg += " Click Update & Restart or run `stratos --update`."
                    cfg.save()
            except Exception as exc:  # noqa: BLE001
                msg = f"Update check failed: {exc}"
            self.bridge.log_added.emit(f"[Update] {msg}")

        threading.Thread(target=work, daemon=True, name="stratos-update").start()

    def _install_pending_update(self) -> None:
        """Install the pending update (if not already installed) and restart STRATOS."""
        import threading

        from .updater import AutoUpdater, restart_application

        if self._update_installed:
            self.shutdown()
            restart_application()
            return
        info = self._pending_update_info
        if info is None:
            return
        cfg = self.config

        def work() -> None:
            try:
                with AutoUpdater(cfg.updates, __version__) as updater:
                    res = updater.install_update(info)
                if res.success:
                    if info.commit_sha and info.tag_name == "main":
                        cfg.updates.installed_commit = info.commit_sha
                    cfg.save()
                    self._update_installed = True
                    self.bridge.log_added.emit(f"[Update] {res.message}")
                    self.bridge.update_available.emit(
                        f"Installed v{info.latest_version} — click Restart Now to relaunch.",
                        True,
                    )
                else:
                    self.bridge.log_added.emit(f"[Update] {res.message}")
                    self.bridge.update_available.emit(f"Update failed: {res.message}", False)
            except Exception as exc:  # noqa: BLE001
                self.bridge.log_added.emit(f"[Update] Install failed: {exc}")

        threading.Thread(target=work, daemon=True, name="stratos-update-install").start()

    def shutdown(self) -> None:
        self.scheduler.stop()
        self.speech.stop()
        self.agent.stop("Shutting down")
        self.voice.stop()
        self.input_monitor.stop()
        self.overlay.clear_annotations()
        self.overlay.close()
        self.panel.close()
        self.provider.close()
        if self.tray is not None:
            self.tray.hide()

    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray = QSystemTrayIcon(_make_tray_icon(self.config.appearance.accent_color))
        self.tray.setToolTip("Dilly AI 2.0 — STRATOS")

        menu = QMenu()
        show_action = QAction("Show / Hide STRATOS Panel (Ctrl+Space)", menu)
        show_action.triggered.connect(self._toggle_panel_visibility)
        menu.addAction(show_action)

        clear_action = QAction("Clear On-Screen Marks", menu)
        clear_action.triggered.connect(self.overlay.clear_annotations)
        menu.addAction(clear_action)

        reset_action = QAction("Reset Session Memory", menu)
        reset_action.triggered.connect(self.agent.reset_memory)
        menu.addAction(reset_action)

        settings_action = QAction("Settings...", menu)
        settings_action.triggered.connect(self._open_settings)
        menu.addAction(settings_action)

        update_action = QAction("Check for Updates...", menu)
        update_action.triggered.connect(lambda: self._check_updates_async(force=True))
        menu.addAction(update_action)

        menu.addSeparator()
        quit_action = QAction("Quit STRATOS", menu)
        quit_action.triggered.connect(QApplication.quit)
        menu.addAction(quit_action)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda reason: self._toggle_panel_visibility()
            if reason == QSystemTrayIcon.ActivationReason.Trigger
            else None
        )
        self.tray.show()

    def _on_state_changed(self, state: str, status_text: str) -> None:
        self.panel.set_agent_state(state, status_text)
        self.overlay.set_agent_state(state)

    def _on_annotation_added(self, ann: object) -> None:
        if isinstance(ann, OverlayAnnotation):
            self.overlay.add_annotation(ann)

    def _on_error(self, err: str) -> None:
        self.panel.show_reply(f"Error: {err}")
        self.panel.append_log(f"[Error] {err}")

    def _submit_instruction(self, text: str) -> None:
        self.agent.submit_instruction(text)

    def _on_voice_transcript(self, text: str) -> None:
        if self.config.voice.discord_call_mode:
            self.panel.append_log(f"[Discord Call]: {text}")
            self.panel.show_reply(f'Call audio: "{text}"')
            self.agent.submit_instruction(
                f"[Discord Voice Call — reply directly out loud using speak]: {text}"
            )
            return
        self.panel.append_log(f"You (voice): {text}")
        self.panel.show_reply(f'Heard: "{text}"')
        self.agent.submit_instruction(text)

    def _on_emergency_stop(self) -> None:
        self.speech.stop()
        self.agent.stop("Stopped")
        self.panel.show_reply("Stopped. Press Ctrl+Space or type/speak when ready.")

    def _on_human_takeover(self, source: str) -> None:
        if self.agent.is_running and self.agent.state not in ("paused", "awaiting_approval"):
            self.agent.pause(f"Paused — you took control ({source})")
            self.panel.show_reply(
                f"Paused because you moved your {source}. Click Resume or give a new instruction."
            )

    def _toggle_pause(self) -> None:
        if self.agent.state == "paused":
            self.agent.resume()
        else:
            self.agent.pause("Paused by user")

    def _on_mode_changed(self, mode: str) -> None:
        if mode in ("auto", "act", "guide", "cyco", "dry-run"):
            self.config.mode = mode  # type: ignore[assignment]
            self.config.save()
            self.panel.append_log(f"Switched mode to {mode.upper()}.")
            if mode == "cyco":
                self.agent.approve_pending_action()

    def _on_debug_toggled(self, enabled: bool) -> None:
        self.config.debug_mode = enabled
        self.config.save()
        logging.getLogger().setLevel(logging.DEBUG if enabled else logging.INFO)
        if enabled:
            from .debugger import default_debug_root

            self.panel.append_log(
                f"[Debug] Advanced Debug Mode ON — saving step snapshots to {default_debug_root()}"
            )
        else:
            self.overlay.clear_debug_hud()
            self.panel.append_log("[Debug] Advanced Debug Mode OFF.")

    def _toggle_mic(self) -> None:
        if not self.voice.is_available:
            self.panel.show_reply(
                "Local Whisper voice is not active. Install voice extras with `pip install -e '.[voice]'` and enable it in Settings."
            )
            return
        muted = self.voice.toggle_mute()
        self.panel.set_mic_state(enabled=True, muted=muted)
        self.panel.append_log("Microphone muted." if muted else "Microphone unmuted (listening locally).")

    def _toggle_panel_visibility(self) -> None:
        if self.panel.isVisible():
            self.panel.hide()
        else:
            self.panel.show()
            self.panel.raise_()
            self.panel.activateWindow()
            self.panel.input_field.setFocus()

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.config, self.monitors, parent=self.panel)
        if dialog.exec():
            new_cfg = dialog.updated_config()
            self._apply_new_config(new_cfg)

    def _apply_new_config(self, new_cfg: SkydiveConfig) -> None:
        provider_changed = (
            new_cfg.provider != self.config.provider
            or new_cfg.ollama_url != self.config.ollama_url
            or new_cfg.devin != self.config.devin
            or new_cfg.cli != self.config.cli
        )
        voice_changed = (
            new_cfg.voice.enabled != self.config.voice.enabled
            or new_cfg.voice.whisper_model != self.config.voice.whisper_model
            or new_cfg.voice.vad_rms_threshold != self.config.voice.vad_rms_threshold
            or new_cfg.voice.silence_duration_s != self.config.voice.silence_duration_s
            or new_cfg.voice.discord_call_mode != self.config.voice.discord_call_mode
            or new_cfg.voice.input_device_name != self.config.voice.input_device_name
        )

        self.config = new_cfg
        self.config.save()
        self.agent.config = new_cfg
        self.input_monitor.safety = new_cfg.safety
        self.speech.output_device = new_cfg.voice.tts_output_device
        self.speech.voice_name = new_cfg.voice.tts_voice
        self.speech.pitch = new_cfg.voice.tts_pitch

        if provider_changed:
            self.agent.stop("Switching provider")
            self.provider.close()
            self.provider = create_provider(new_cfg)
            self.agent.provider = self.provider
            ok, status = self.provider.health_check()
            self.panel.append_log(status)
            if not ok:
                self.panel.show_reply(status)

        self.active_monitor = self._pick_monitor(new_cfg.monitor_index)
        self.overlay.set_monitor(self.active_monitor)
        self.overlay.apply_appearance(
            accent_color=new_cfg.appearance.overlay_color,
            panel_bg=new_cfg.appearance.panel_bg,
            panel_text=new_cfg.appearance.panel_text,
            show_border_glow=new_cfg.appearance.show_screen_border_glow,
        )
        self.panel.apply_config(new_cfg)
        self._position_panel_top_center()

        if voice_changed:
            self.voice.stop()
            self.voice = LocalVoiceListener(
                config=new_cfg.voice,
                on_transcript=lambda txt: self.bridge.voice_transcript.emit(txt),
                on_stop_phrase=lambda: self.bridge.emergency_stop.emit(),
                on_audio_level=lambda lvl: self.bridge.voice_level.emit(lvl),
                on_status=lambda msg: self.bridge.voice_status.emit(msg),
            )
            ok, msg = self.voice.start()
            self.panel.set_mic_state(enabled=ok, muted=self.voice.is_muted, detail=msg)
            self.panel.append_log(f"[Voice] {msg}")


def run_desktop_app(config: SkydiveConfig) -> int:
    if sys.platform == "win32":
        try:  # Own taskbar identity so Windows shows the STRATOS icon, not python's
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DillyAI.STRATOS")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setWindowIcon(_make_tray_icon())
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("Dilly AI 2.0 — STRATOS")

    controller = SkydiveApplication(config=config)
    app.aboutToQuit.connect(controller.shutdown)
    controller.start()
    return app.exec()
