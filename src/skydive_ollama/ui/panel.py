"""Floating top-center Skydive control pill with voice/text input, approvals, and live status."""

from __future__ import annotations

import html
import math
from pathlib import Path

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..config import AgentMode, SkydiveConfig


class StatusOrb(QWidget):
    """Animated glowing orb representing Skydive's live state and mic energy."""

    def __init__(self, accent: str = "#38bdf8", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(26, 26)
        self._accent = accent
        self._state = "idle"
        self._audio_level = 0.0
        self._phase = 0.0

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def set_state(self, state: str) -> None:
        self._state = state
        self.update()

    def set_accent(self, accent: str) -> None:
        self._accent = accent
        self.update()

    def set_audio_level(self, level: float) -> None:
        self._audio_level = max(0.0, min(1.0, level))
        self.update()

    def _tick(self) -> None:
        self._phase = (self._phase + 0.16) % (2.0 * math.pi)
        if self._state != "idle" or self._audio_level > 0.03:
            self.update()

    def _color_for_state(self) -> QColor:
        colors = {
            "idle": "#64748b",
            "listening": self._accent,
            "watching": self._accent,
            "thinking": "#a855f7",
            "acting": self._accent,
            "guiding": "#10b981",
            "paused": "#f59e0b",
            "awaiting_approval": "#f59e0b",
            "error": "#f43f5e",
        }
        return QColor(colors.get(self._state, self._accent))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        base = self._color_for_state()

        pulse = 0.0 if self._state == "idle" else 0.5 + 0.5 * math.sin(self._phase)
        energy = max(pulse * 0.5, self._audio_level)

        # Outer halo
        halo_r = 8.0 + energy * 4.5
        grad = QRadialGradient(cx, cy, halo_r)
        glow = QColor(base)
        glow.setAlpha(int(120 + energy * 90))
        grad.setColorAt(0.0, glow)
        edge = QColor(base)
        edge.setAlpha(0)
        grad.setColorAt(1.0, edge)
        painter.setBrush(grad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(cx - halo_r, cy - halo_r, halo_r * 2, halo_r * 2))

        # Solid inner core
        core_r = 5.5 + energy * 1.4
        painter.setBrush(base)
        painter.drawEllipse(QRectF(cx - core_r, cy - core_r, core_r * 2, core_r * 2))


class SkydivePanel(QWidget):
    """Floating compact Skydive control panel anchored at top-center of the screen."""

    instruction_submitted = Signal(str)
    stop_requested = Signal()
    pause_toggled = Signal()
    mode_changed = Signal(str)
    mic_toggled = Signal()
    clear_overlay_requested = Signal()
    settings_requested = Signal()
    approve_requested = Signal()
    deny_requested = Signal()
    reset_memory_requested = Signal()
    close_requested = Signal()
    update_install_requested = Signal()
    debug_toggled = Signal(bool)

    def __init__(self, config: SkydiveConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._drag_pos: QPoint | None = None
        self._is_paused = False
        self._is_running = False
        self._mic_muted = config.voice.start_muted or not config.voice.enabled
        self._log_visible = False

        self.setWindowTitle("Dilly AI 2.0 — STRATOS")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumWidth(640)
        self.setMaximumWidth(780)

        self._build_ui()
        self.apply_config(config)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        # --- Top Bar: Orb, Status, Mode pills, Controls ---
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        logo_path = Path(__file__).resolve().parent.parent / "assets" / "stratos.png"
        if logo_path.exists():
            self.logo_label = QLabel(self)
            self.logo_label.setPixmap(
                QPixmap(str(logo_path)).scaled(
                    34,
                    34,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self.logo_label.setFixedSize(34, 34)
            top_row.addWidget(self.logo_label)

        self.orb = StatusOrb(accent=self.config.appearance.accent_color, parent=self)
        top_row.addWidget(self.orb)

        status_col = QVBoxLayout()
        status_col.setSpacing(0)
        self.title_label = QLabel("STRATOS · Dilly AI 2.0", self)
        self.title_label.setObjectName("titleLabel")
        self.status_label = QLabel("Ready — press Ctrl+Space or talk", self)
        self.status_label.setObjectName("statusLabel")
        status_col.addWidget(self.title_label)
        status_col.addWidget(self.status_label)
        top_row.addLayout(status_col, stretch=1)

        # Mode buttons: Auto | Act | Guide | Cyco
        self._mode_buttons: dict[AgentMode, QPushButton] = {}
        mode_container = QFrame(self)
        mode_container.setObjectName("modeBox")
        mode_layout = QHBoxLayout(mode_container)
        mode_layout.setContentsMargins(3, 3, 3, 3)
        mode_layout.setSpacing(2)
        for mode_key, caption, tip in (
            ("auto", "Auto", "Act on tasks or draw teaching pointers when asked 'show me'"),
            ("act", "Act", "Click, type, and operate apps directly"),
            ("guide", "Guide", "Teach-only: draw pointers, circles, and notes without clicking"),
            ("dry-run", "Dry", "Dry-run: preview where STRATOS would click/type without acting"),
            ("cyco", "Cyco", "Full autonomy: auto-accepts every action without asking (double-Esc still stops)"),
        ):
            btn = QPushButton(caption, mode_container)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setObjectName("cycoModeBtn" if mode_key == "cyco" else "modeBtn")
            btn.clicked.connect(lambda _checked, m=mode_key: self._select_mode(m))
            mode_layout.addWidget(btn)
            self._mode_buttons[mode_key] = btn  # type: ignore[index]
        top_row.addWidget(mode_container)

        # Mic toggle
        self.mic_btn = QPushButton("Mic On", self)
        self.mic_btn.setObjectName("pillBtn")
        self.mic_btn.setToolTip(f"Toggle local Whisper microphone ({self.config.mic_hotkey})")
        self.mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mic_btn.clicked.connect(self.mic_toggled.emit)
        top_row.addWidget(self.mic_btn)

        # Clear overlay marks button
        self.clear_btn = QPushButton("Clear", self)
        self.clear_btn.setObjectName("pillBtn")
        self.clear_btn.setToolTip("Clear pointers, highlights, and notes on screen")
        self.clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_btn.clicked.connect(self.clear_overlay_requested.emit)
        self.clear_btn.setVisible(False)
        top_row.addWidget(self.clear_btn)

        # Pause / Resume
        self.pause_btn = QPushButton("Pause", self)
        self.pause_btn.setObjectName("pillBtn")
        self.pause_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pause_btn.clicked.connect(self.pause_toggled.emit)
        self.pause_btn.setVisible(False)
        top_row.addWidget(self.pause_btn)

        # Stop button
        self.stop_btn = QPushButton("Stop", self)
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setToolTip("Stop immediately (or double-tap Esc)")
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        self.stop_btn.setVisible(False)
        top_row.addWidget(self.stop_btn)

        # Activity log toggle
        self.log_btn = QPushButton("Log", self)
        self.log_btn.setObjectName("iconBtn")
        self.log_btn.setToolTip("Toggle live step log")
        self.log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.log_btn.clicked.connect(self._toggle_log)
        top_row.addWidget(self.log_btn)

        # Advanced Debug Mode toggle
        self.debug_btn = QPushButton("Dbg", self)
        self.debug_btn.setCheckable(True)
        self.debug_btn.setObjectName("debugBtn")
        self.debug_btn.setToolTip(
            "Toggle Advanced Debug Mode (verbose logs + save step screenshots/prompts/JSON)"
        )
        self.debug_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.debug_btn.clicked.connect(self._on_debug_clicked)
        top_row.addWidget(self.debug_btn)

        # Settings button
        self.settings_btn = QPushButton("⚙", self)
        self.settings_btn.setObjectName("iconBtn")
        self.settings_btn.setToolTip("Settings (Ollama model, speed, voice, privacy, colors)")
        self.settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_btn.clicked.connect(self.settings_requested.emit)
        top_row.addWidget(self.settings_btn)

        # Close button
        self.close_btn = QPushButton("✕", self)
        self.close_btn.setObjectName("closeBtn")
        self.close_btn.setToolTip("Quit STRATOS")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.close_requested.emit)
        top_row.addWidget(self.close_btn)

        outer.addLayout(top_row)

        # --- Prompt Input Row ---
        input_row = QHBoxLayout()
        input_row.setSpacing(8)

        self.input_field = QLineEdit(self)
        self.input_field.setObjectName("promptInput")
        self.input_field.setPlaceholderText(
            "Tell STRATOS what to do, steer mid-task, or ask 'Show me where...'"
        )
        self.input_field.returnPressed.connect(self._submit_input)
        input_row.addWidget(self.input_field, stretch=1)

        self.send_btn = QPushButton("Send", self)
        self.send_btn.setObjectName("primaryBtn")
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.clicked.connect(self._submit_input)
        input_row.addWidget(self.send_btn)

        outer.addLayout(input_row)

        # --- Quick-Action Macro Chips ---
        if self.config.quick_macros:
            macro_row = QHBoxLayout()
            macro_row.setSpacing(6)
            for item in self.config.quick_macros[:5]:
                lbl = str(item.get("label") or "").strip()
                prm = str(item.get("prompt") or "").strip()
                if not lbl or not prm:
                    continue
                chip = QPushButton(lbl, self)
                chip.setObjectName("macroChip")
                chip.setToolTip(prm)
                chip.setCursor(Qt.CursorShape.PointingHandCursor)
                chip.clicked.connect(lambda _checked=False, p=prm: self._run_macro(p))
                macro_row.addWidget(chip)
            macro_row.addStretch(1)
            outer.addLayout(macro_row)

        # --- Update Available Banner (hidden until an update is found) ---
        self.update_frame = QFrame(self)
        self.update_frame.setObjectName("updateFrame")
        up_layout = QHBoxLayout(self.update_frame)
        up_layout.setContentsMargins(10, 7, 10, 7)
        up_layout.setSpacing(8)

        self.update_label = QLabel("", self.update_frame)
        self.update_label.setWordWrap(True)
        self.update_label.setObjectName("updateLabel")
        up_layout.addWidget(self.update_label, stretch=1)

        self.update_now_btn = QPushButton("Update & Restart", self.update_frame)
        self.update_now_btn.setObjectName("approveBtn")
        self.update_now_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.update_now_btn.clicked.connect(self._on_update_clicked)
        up_layout.addWidget(self.update_now_btn)

        later_btn = QPushButton("Later", self.update_frame)
        later_btn.setObjectName("pillBtn")
        later_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        later_btn.clicked.connect(self._dismiss_update)
        up_layout.addWidget(later_btn)

        self.update_frame.setVisible(False)
        outer.addWidget(self.update_frame)

        # --- Risky Action Approval Banner (hidden until needed) ---
        self.approval_frame = QFrame(self)
        self.approval_frame.setObjectName("approvalFrame")
        app_layout = QHBoxLayout(self.approval_frame)
        app_layout.setContentsMargins(10, 8, 10, 8)
        app_layout.setSpacing(8)

        self.approval_label = QLabel("", self.approval_frame)
        self.approval_label.setWordWrap(True)
        self.approval_label.setObjectName("approvalLabel")
        app_layout.addWidget(self.approval_label, stretch=1)

        approve_btn = QPushButton("Approve", self.approval_frame)
        approve_btn.setObjectName("approveBtn")
        approve_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        approve_btn.clicked.connect(self._on_approve)
        app_layout.addWidget(approve_btn)

        deny_btn = QPushButton("Deny", self.approval_frame)
        deny_btn.setObjectName("stopBtn")
        deny_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        deny_btn.clicked.connect(self._on_deny)
        app_layout.addWidget(deny_btn)

        self.approval_frame.setVisible(False)
        outer.addWidget(self.approval_frame)

        # --- On-screen reply card (hidden when empty) ---
        self.reply_label = QLabel("", self)
        self.reply_label.setObjectName("replyLabel")
        self.reply_label.setWordWrap(True)
        self.reply_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reply_label.setVisible(False)
        outer.addWidget(self.reply_label)

        # --- Expandable live action log ---
        self.log_box = QTextEdit(self)
        self.log_box.setObjectName("logBox")
        self.log_box.setReadOnly(True)
        self.log_box.setFixedHeight(110)
        self.log_box.setVisible(False)
        outer.addWidget(self.log_box)

    def apply_config(self, config: SkydiveConfig) -> None:
        self.config = config
        bg = config.appearance.panel_bg
        fg = config.appearance.panel_text
        accent = config.appearance.accent_color
        self.orb.set_accent(accent)
        self.setWindowOpacity(config.appearance.panel_opacity)

        self.title_label.setText(f"STRATOS · {config.active_model_label()}")
        self._update_mode_buttons(config.mode)
        self.set_debug_mode(config.debug_mode)
        self.set_mic_state(enabled=config.voice.enabled, muted=self._mic_muted)

        self._bg_color = QColor(bg)
        self._accent_color = QColor(accent)

        self.setStyleSheet(
            f"""
            QLabel#titleLabel {{
                color: {fg};
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0.5px;
            }}
            QLabel#statusLabel {{
                color: rgba(203, 213, 225, 0.85);
                font-size: 11px;
            }}
            QFrame#modeBox {{
                background: rgba(255, 255, 255, 0.06);
                border-radius: 9px;
            }}
            QPushButton#modeBtn, QPushButton#cycoModeBtn {{
                background: transparent;
                color: rgba(226, 232, 240, 0.78);
                border: none;
                border-radius: 7px;
                padding: 4px 9px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#modeBtn:checked {{
                background: {accent};
                color: #0b1120;
            }}
            QPushButton#cycoModeBtn:checked {{
                background: #e11d48;
                color: white;
            }}
            QPushButton#pillBtn, QPushButton#iconBtn {{
                background: rgba(255, 255, 255, 0.08);
                color: {fg};
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 8px;
                padding: 5px 10px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#pillBtn:hover, QPushButton#iconBtn:hover {{
                background: rgba(255, 255, 255, 0.16);
                border: 1px solid {accent};
            }}
            QPushButton#debugBtn {{
                background: rgba(255, 255, 255, 0.08);
                color: rgba(226, 232, 240, 0.8);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 8px;
                padding: 5px 8px;
                font-size: 11px;
                font-weight: 700;
            }}
            QPushButton#debugBtn:checked {{
                background: #f59e0b;
                color: #0b1120;
                border: 1px solid #fbbf24;
            }}
            QPushButton#closeBtn {{
                background: rgba(255, 255, 255, 0.08);
                color: rgba(226, 232, 240, 0.85);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 8px;
                padding: 5px 9px;
                font-size: 11px;
                font-weight: 700;
            }}
            QPushButton#closeBtn:hover {{
                background: #e11d48;
                color: white;
                border: 1px solid #f43f5e;
            }}
            QPushButton#primaryBtn {{
                background: {accent};
                color: #0b1120;
                border: none;
                border-radius: 12px;
                padding: 9px 18px;
                font-size: 12px;
                font-weight: 700;
            }}
            QPushButton#primaryBtn:hover {{
                background: #7dd3fc;
            }}
            QPushButton#stopBtn {{
                background: #e11d48;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 5px 11px;
                font-size: 11px;
                font-weight: 700;
            }}
            QPushButton#stopBtn:hover {{
                background: #f43f5e;
            }}
            QPushButton#approveBtn {{
                background: #10b981;
                color: #052e16;
                border: none;
                border-radius: 8px;
                padding: 5px 11px;
                font-size: 11px;
                font-weight: 700;
            }}
            QLineEdit#promptInput {{
                background: rgba(255, 255, 255, 0.07);
                color: {fg};
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 12px;
                padding: 9px 14px;
                font-size: 13px;
            }}
            QLineEdit#promptInput:focus {{
                border: 1px solid {accent};
            }}
            QFrame#approvalFrame {{
                background: rgba(245, 158, 11, 0.16);
                border: 1px solid #f59e0b;
                border-radius: 10px;
            }}
            QFrame#updateFrame {{
                background: rgba(16, 185, 129, 0.14);
                border: 1px solid #10b981;
                border-radius: 10px;
            }}
            QLabel#updateLabel {{
                color: #d1fae5;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton#macroChip {{
                background: rgba(255, 255, 255, 0.05);
                color: rgba(226, 232, 240, 0.85);
                border: 1px solid rgba(255, 255, 255, 0.10);
                border-radius: 10px;
                padding: 3px 9px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#macroChip:hover {{
                background: rgba(255, 255, 255, 0.14);
                border: 1px solid {accent};
            }}
            QLabel#approvalLabel {{
                color: #fef3c7;
                font-size: 12px;
                font-weight: 600;
            }}
            QLabel#replyLabel {{
                background: rgba(255, 255, 255, 0.06);
                color: {fg};
                border-left: 3px solid {accent};
                border-radius: 8px;
                padding: 8px 10px;
                font-size: 12px;
            }}
            QTextEdit#logBox {{
                background: rgba(0, 0, 0, 0.35);
                color: #cbd5e1;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 8px;
                font-family: monospace;
                font-size: 11px;
            }}
            """
        )
        self.adjustSize()
        self.update()

    def _select_mode(self, mode: str) -> None:
        self._update_mode_buttons(mode)
        self.mode_changed.emit(mode)
        if mode == "cyco" and self.approval_frame.isVisible():
            self._on_approve()

    def _update_mode_buttons(self, active_mode: str) -> None:
        for key, btn in self._mode_buttons.items():
            btn.setChecked(key == active_mode)

    def _submit_input(self) -> None:
        text = self.input_field.text().strip()
        if not text:
            return
        self.input_field.clear()
        self.append_log(f"You: {text}")
        self.instruction_submitted.emit(text)

    def _toggle_log(self) -> None:
        self._log_visible = not self._log_visible
        self.log_box.setVisible(self._log_visible)
        self.adjustSize()

    def _on_approve(self) -> None:
        self.approval_frame.setVisible(False)
        self.adjustSize()
        self.approve_requested.emit()

    def _on_deny(self) -> None:
        self.approval_frame.setVisible(False)
        self.adjustSize()
        self.deny_requested.emit()

    def _run_macro(self, prompt: str) -> None:
        self.append_log(f"Macro: {prompt}")
        self.instruction_submitted.emit(prompt)

    def _on_update_clicked(self) -> None:
        self.update_now_btn.setEnabled(False)
        self.update_now_btn.setText("Updating...")
        self.update_install_requested.emit()

    def _dismiss_update(self) -> None:
        self.update_frame.setVisible(False)
        self.adjustSize()

    def show_update_banner(self, message: str, ready_to_restart: bool = False) -> None:
        self.update_label.setText(message)
        self.update_now_btn.setEnabled(True)
        self.update_now_btn.setText("Restart Now" if ready_to_restart else "Update & Restart")
        self.update_frame.setVisible(True)
        self.adjustSize()

    def set_agent_state(self, state: str, status_text: str) -> None:
        self._is_running = state not in ("idle", "error")
        self._is_paused = state == "paused"
        self.orb.set_state(state)
        self.status_label.setText(status_text)

        self.stop_btn.setVisible(self._is_running)
        self.pause_btn.setVisible(self._is_running)
        self.pause_btn.setText("Resume" if self._is_paused else "Pause")
        if state != "awaiting_approval":
            self.approval_frame.setVisible(False)
        self.adjustSize()

    def set_mic_state(self, enabled: bool, muted: bool, detail: str = "") -> None:
        self._mic_muted = muted
        if not enabled:
            self.mic_btn.setText("Mic Off")
            self.mic_btn.setToolTip(detail or "Install voice extras to enable local Whisper")
        elif muted:
            self.mic_btn.setText("Muted")
            self.mic_btn.setToolTip("Click or press Cmd/Ctrl+D to unmute microphone")
        else:
            self.mic_btn.setText("Mic Live")
            self.mic_btn.setToolTip("Listening locally via Whisper (Cmd/Ctrl+D to mute)")

    def set_audio_level(self, level: float) -> None:
        self.orb.set_audio_level(level)

    def set_annotation_count(self, count: int) -> None:
        self.clear_btn.setVisible(count > 0)
        if count > 0:
            self.clear_btn.setText(f"Clear ({count})")
        self.adjustSize()

    def show_reply(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            self.reply_label.setVisible(False)
        else:
            self.reply_label.setText(cleaned)
            self.reply_label.setVisible(True)
        self.adjustSize()

    def show_approval_request(self, action_desc: str, reason: str) -> None:
        self.approval_label.setText(f"Review before proceeding: {action_desc}\n{reason}")
        self.approval_frame.setVisible(True)
        self.adjustSize()

    def _on_debug_clicked(self, checked: bool) -> None:
        self.set_debug_mode(checked)
        self.debug_toggled.emit(checked)

    def set_debug_mode(self, enabled: bool) -> None:
        self.debug_btn.setChecked(enabled)
        self.log_box.setFixedHeight(220 if enabled else 110)
        if enabled and not self._log_visible:
            self._log_visible = True
            self.log_box.setVisible(True)
        self.adjustSize()

    def append_log(self, line: str) -> None:
        color = "#cbd5e1"
        if line.startswith("[Thinking]"):
            color = "#a78bfa"
        elif line.startswith("[Debug]"):
            color = "#38bdf8"
        elif line.startswith("[Timing]") or line.startswith("[Instant]"):
            color = "#94a3b8"
        elif line.startswith("[Update]"):
            color = "#34d399"
        elif line.startswith("You:"):
            color = self._accent_color.name()
        elif line.startswith("[Step"):
            color = "#fbbf24"
        self.log_box.append(f'<span style="color:{color}">{html.escape(line)}</span>')
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 16.0, 16.0)

        top = QColor(self._bg_color).lighter(125)
        bottom = QColor(self._bg_color).darker(130)
        top.setAlpha(245)
        bottom.setAlpha(245)
        grad = QLinearGradient(0, 0, 0, self.height())
        grad.setColorAt(0.0, top)
        grad.setColorAt(1.0, bottom)
        painter.fillPath(path, grad)

        # Soft accent glow along the top edge
        glow = QRadialGradient(self.width() / 2.0, 0.0, self.width() * 0.55)
        tint = QColor(self._accent_color)
        tint.setAlpha(46)
        clear = QColor(self._accent_color)
        clear.setAlpha(0)
        glow.setColorAt(0.0, tint)
        glow.setColorAt(1.0, clear)
        painter.fillPath(path, glow)

        border = QLinearGradient(0, 0, 0, self.height())
        edge_hi = QColor(self._accent_color)
        edge_hi.setAlpha(120)
        edge_lo = QColor(255, 255, 255, 22)
        border.setColorAt(0.0, edge_hi)
        border.setColorAt(1.0, edge_lo)
        painter.setPen(QPen(border, 1.2))
        painter.drawPath(path)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_pos = None
        super().mouseReleaseEvent(event)
