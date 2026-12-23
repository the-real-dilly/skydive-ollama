"""Tabbed Settings Dialog for Ollama models, action speed, voice, privacy, and appearance."""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..config import RECOMMENDED_VISION_MODELS, SkydiveConfig
from ..models import MonitorBounds
from ..ollama_client import OllamaClient, OllamaError


class SettingsDialog(QDialog):
    """Modal dialog for configuring Skydive Ollama."""

    def __init__(
        self,
        config: SkydiveConfig,
        monitors: list[MonitorBounds],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Skydive for Ollama — Settings")
        self.setMinimumSize(560, 460)
        self._config = config.model_copy(deep=True)
        self._monitors = monitors or [MonitorBounds(index=1, left=0, top=0, width=1920, height=1080)]

        layout = QVBoxLayout(self)
        tabs = QTabWidget(self)
        tabs.addTab(self._build_ollama_tab(), "Ollama & Screen")
        tabs.addTab(self._build_behavior_tab(), "Behavior")
        tabs.addTab(self._build_voice_tab(), "Voice")
        tabs.addTab(self._build_safety_tab(), "Safety & Privacy")
        tabs.addTab(self._build_appearance_tab(), "Appearance")
        layout.addWidget(tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._refresh_models()

    def _build_ollama_tab(self) -> QWidget:
        tab = QWidget(self)
        form = QFormLayout(tab)

        url_row = QHBoxLayout()
        self.url_edit = QLineEdit(self._config.ollama_url, tab)
        test_btn = QPushButton("Test & Refresh", tab)
        test_btn.clicked.connect(self._refresh_models)
        url_row.addWidget(self.url_edit, stretch=1)
        url_row.addWidget(test_btn)
        form.addRow("Ollama URL:", url_row)

        self.conn_status = QLabel("Click 'Test & Refresh' to check Ollama.", tab)
        self.conn_status.setWordWrap(True)
        form.addRow("Status:", self.conn_status)

        self.model_combo = QComboBox(tab)
        self.model_combo.setEditable(True)
        self.model_combo.setEditText(self._config.model)
        form.addRow("Vision Model:", self.model_combo)

        rec_lines = "\n".join(f"• ollama pull {name} — {desc}" for name, desc in RECOMMENDED_VISION_MODELS[:4])
        rec_label = QLabel(f"Recommended local vision models:\n{rec_lines}", tab)
        rec_label.setWordWrap(True)
        rec_label.setStyleSheet("color: #64748b; font-size: 11px;")
        form.addRow("", rec_label)

        self.monitor_combo = QComboBox(tab)
        for m in self._monitors:
            self.monitor_combo.addItem(f"Display {m.index} ({m.width}×{m.height})", m.index)
        idx = self.monitor_combo.findData(self._config.monitor_index)
        if idx >= 0:
            self.monitor_combo.setCurrentIndex(idx)
        form.addRow("Target Monitor:", self.monitor_combo)

        self.grid_check = QCheckBox(
            "Overlay 0-1000 coordinate grid on images sent to Ollama (improves click accuracy)",
            tab,
        )
        self.grid_check.setChecked(self._config.show_coordinate_grid)
        form.addRow("Grounding:", self.grid_check)

        self.capture_width_spin = QSpinBox(tab)
        self.capture_width_spin.setRange(640, 2560)
        self.capture_width_spin.setSingleStep(128)
        self.capture_width_spin.setValue(self._config.capture_max_width)
        self.capture_width_spin.setSuffix(" px")
        form.addRow("Max Capture Width:", self.capture_width_spin)

        return tab

    def _build_behavior_tab(self) -> QWidget:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self.speed_combo = QComboBox(tab)
        for key, label in (
            ("deliberate", "Deliberate (slow cursor — easy to follow & catch mistakes)"),
            ("balanced", "Balanced (default)"),
            ("fast", "Fast (minimal pause between actions)"),
        ):
            self.speed_combo.addItem(label, key)
        idx = self.speed_combo.findData(self._config.action_speed)
        if idx >= 0:
            self.speed_combo.setCurrentIndex(idx)
        form.addRow("Action Speed:", self.speed_combo)

        self.max_steps_spin = QSpinBox(tab)
        self.max_steps_spin.setRange(1, 200)
        self.max_steps_spin.setValue(self._config.max_steps_per_task)
        form.addRow("Max Steps / Task:", self.max_steps_spin)

        self.temp_spin = QDoubleSpinBox(tab)
        self.temp_spin.setRange(0.0, 1.5)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setValue(self._config.temperature)
        form.addRow("Temperature:", self.temp_spin)

        self.custom_instructions_edit = QTextEdit(tab)
        self.custom_instructions_edit.setPlaceholderText(
            "Example: Save exports to Desktop/Reports. Prefer Firefox over Chrome. Always ask before sending emails."
        )
        self.custom_instructions_edit.setPlainText(self._config.custom_instructions)
        self.custom_instructions_edit.setFixedHeight(140)
        form.addRow("Custom Instructions:", self.custom_instructions_edit)

        return tab

    def _build_voice_tab(self) -> QWidget:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self.voice_enabled_check = QCheckBox("Enable local offline Whisper voice control", tab)
        self.voice_enabled_check.setChecked(self._config.voice.enabled)
        form.addRow("Voice:", self.voice_enabled_check)

        self.whisper_combo = QComboBox(tab)
        self.whisper_combo.setEditable(True)
        for model in ("tiny.en", "base.en", "small.en", "medium.en", "large-v3-turbo"):
            self.whisper_combo.addItem(model)
        self.whisper_combo.setEditText(self._config.voice.whisper_model)
        form.addRow("Whisper Model:", self.whisper_combo)

        self.vad_spin = QDoubleSpinBox(tab)
        self.vad_spin.setRange(0.002, 0.2)
        self.vad_spin.setDecimals(3)
        self.vad_spin.setSingleStep(0.005)
        self.vad_spin.setValue(self._config.voice.vad_rms_threshold)
        form.addRow("Mic Sensitivity (RMS):", self.vad_spin)

        self.silence_spin = QDoubleSpinBox(tab)
        self.silence_spin.setRange(0.3, 3.0)
        self.silence_spin.setSingleStep(0.1)
        self.silence_spin.setValue(self._config.voice.silence_duration_s)
        self.silence_spin.setSuffix(" s")
        form.addRow("Silence Cutoff:", self.silence_spin)

        note = QLabel(
            "Audio stays 100% on your machine. Say 'stop' or 'cancel' anytime to abort.\n"
            f"Hotkey to mute/unmute mic: {self._config.mic_hotkey}",
            tab,
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #64748b; font-size: 11px;")
        form.addRow("", note)

        return tab

    def _build_safety_tab(self) -> QWidget:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self.confirm_risky_check = QCheckBox(
            "Pause and ask for approval before risky actions (deletes, sends, payments, shell commands)",
            tab,
        )
        self.confirm_risky_check.setChecked(self._config.safety.confirm_risky_actions)
        form.addRow("Review Gate:", self.confirm_risky_check)

        self.human_takeover_check = QCheckBox(
            "Pause automatically when you move your mouse or start typing",
            tab,
        )
        self.human_takeover_check.setChecked(self._config.safety.pause_on_human_input)
        form.addRow("Human Priority:", self.human_takeover_check)

        self.blocked_apps_edit = QTextEdit(tab)
        self.blocked_apps_edit.setPlainText("\n".join(self._config.safety.blocked_apps))
        self.blocked_apps_edit.setFixedHeight(120)
        form.addRow("Blocked Apps\n(one per line):", self.blocked_apps_edit)

        hotkey_info = QLabel(
            "Emergency Stop: Press Esc twice within 1 second (or click Stop / say 'stop').\n"
            f"Show/Hide Panel: {self._config.toggle_hotkey}",
            tab,
        )
        hotkey_info.setWordWrap(True)
        hotkey_info.setStyleSheet("color: #64748b; font-size: 11px;")
        form.addRow("Shortcuts:", hotkey_info)

        return tab

    def _build_appearance_tab(self) -> QWidget:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self._colors = {
            "panel_bg": self._config.appearance.panel_bg,
            "panel_text": self._config.appearance.panel_text,
            "accent_color": self._config.appearance.accent_color,
            "overlay_color": self._config.appearance.overlay_color,
        }
        self._color_buttons: dict[str, QPushButton] = {}

        for key, label in (
            ("panel_bg", "Panel Background:"),
            ("panel_text", "Panel Text:"),
            ("accent_color", "Accent Color:"),
            ("overlay_color", "Overlay Pointers & Highlights:"),
        ):
            btn = QPushButton(self._colors[key], tab)
            self._style_color_button(btn, self._colors[key])
            btn.clicked.connect(lambda _checked, k=key: self._pick_color(k))
            self._color_buttons[key] = btn
            form.addRow(label, btn)

        self.opacity_spin = QDoubleSpinBox(tab)
        self.opacity_spin.setRange(0.4, 1.0)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(self._config.appearance.panel_opacity)
        form.addRow("Panel Opacity:", self.opacity_spin)

        self.glow_check = QCheckBox("Show ambient screen-edge glow while Skydive is active", tab)
        self.glow_check.setChecked(self._config.appearance.show_screen_border_glow)
        form.addRow("Screen Glow:", self.glow_check)

        return tab

    def _style_color_button(self, btn: QPushButton, hex_color: str) -> None:
        c = QColor(hex_color)
        text_col = "#0f172a" if c.lightness() > 140 else "#f8fafc"
        btn.setText(hex_color)
        btn.setStyleSheet(
            f"background-color: {hex_color}; color: {text_col}; font-weight: 600; padding: 5px 12px; border-radius: 6px;"
        )

    def _pick_color(self, key: str) -> None:
        chosen = QColorDialog.getColor(QColor(self._colors[key]), self, f"Choose {key}")
        if chosen.isValid():
            hex_val = chosen.name()
            self._colors[key] = hex_val
            self._style_color_button(self._color_buttons[key], hex_val)

    def _refresh_models(self) -> None:
        url = self.url_edit.text().strip() or "http://localhost:11434"
        current_model = self.model_combo.currentText().strip() or self._config.model
        try:
            with OllamaClient(base_url=url, timeout_s=5.0) as client:
                ok, status = client.health_check()
                self.conn_status.setText(status)
                if not ok:
                    return
                models = client.list_models()
                self.model_combo.clear()
                for m in models:
                    self.model_combo.addItem(m.display_label, m.name)
                idx = self.model_combo.findData(current_model)
                if idx >= 0:
                    self.model_combo.setCurrentIndex(idx)
                else:
                    self.model_combo.setEditText(current_model)
        except OllamaError as exc:
            self.conn_status.setText(str(exc))

    def updated_config(self) -> SkydiveConfig:
        cfg = self._config.model_copy(deep=True)
        cfg.ollama_url = self.url_edit.text().strip() or "http://localhost:11434"

        selected_data = self.model_combo.currentData()
        text_val = self.model_combo.currentText().strip()
        if selected_data and self.model_combo.currentText() == self.model_combo.itemText(
            self.model_combo.currentIndex()
        ):
            cfg.model = str(selected_data)
        else:
            cfg.model = text_val or cfg.model

        cfg.monitor_index = int(self.monitor_combo.currentData() or 1)
        cfg.show_coordinate_grid = self.grid_check.isChecked()
        cfg.capture_max_width = int(self.capture_width_spin.value())

        cfg.action_speed = self.speed_combo.currentData() or "balanced"
        cfg.max_steps_per_task = int(self.max_steps_spin.value())
        cfg.temperature = float(self.temp_spin.value())
        cfg.custom_instructions = self.custom_instructions_edit.toPlainText().strip()

        cfg.voice.enabled = self.voice_enabled_check.isChecked()
        cfg.voice.whisper_model = self.whisper_combo.currentText().strip() or "base.en"
        cfg.voice.vad_rms_threshold = float(self.vad_spin.value())
        cfg.voice.silence_duration_s = float(self.silence_spin.value())

        cfg.safety.confirm_risky_actions = self.confirm_risky_check.isChecked()
        cfg.safety.pause_on_human_input = self.human_takeover_check.isChecked()
        cfg.safety.blocked_apps = [
            line.strip()
            for line in self.blocked_apps_edit.toPlainText().splitlines()
            if line.strip()
        ]

        cfg.appearance.panel_bg = self._colors["panel_bg"]
        cfg.appearance.panel_text = self._colors["panel_text"]
        cfg.appearance.accent_color = self._colors["accent_color"]
        cfg.appearance.overlay_color = self._colors["overlay_color"]
        cfg.appearance.panel_opacity = float(self.opacity_spin.value())
        cfg.appearance.show_screen_border_glow = self.glow_check.isChecked()
        return cfg
