"""Tabbed Settings Dialog for Ollama and Coding CLIs (OpenAI, Devin, Gemini, Anthropic)."""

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
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    CLI_PROVIDER_DEFAULTS,
    RECOMMENDED_VISION_MODELS,
    SkydiveConfig,
)
from ..models import MonitorBounds
from ..providers import ProviderError, create_provider


class SettingsDialog(QDialog):
    """Modal dialog for configuring Dilly AI 2.0 — STRATOS."""

    def __init__(
        self,
        config: SkydiveConfig,
        monitors: list[MonitorBounds],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Dilly AI 2.0 — STRATOS · Settings")
        self.setMinimumSize(620, 520)
        self._config = config.model_copy(deep=True)
        self._monitors = monitors or [MonitorBounds(index=1, left=0, top=0, width=1920, height=1080)]

        accent = self._config.appearance.accent_color
        self.setStyleSheet(
            f"""
            QDialog {{ background: #0b1220; color: #e2e8f0; }}
            QLabel, QCheckBox, QRadioButton {{ color: #e2e8f0; }}
            QTabWidget::pane {{ border: 1px solid #1e293b; border-radius: 10px; background: #0f172a; }}
            QTabBar::tab {{
                background: transparent; color: #94a3b8; padding: 8px 14px;
                border-top-left-radius: 8px; border-top-right-radius: 8px; margin-right: 2px;
            }}
            QTabBar::tab:selected {{ background: #0f172a; color: {accent}; font-weight: 700; }}
            QTabBar::tab:hover {{ color: #e2e8f0; }}
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
                background: #111a2e; color: #e2e8f0; border: 1px solid #243049;
                border-radius: 8px; padding: 5px 8px;
            }}
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
                border: 1px solid {accent};
            }}
            QComboBox QAbstractItemView {{
                background: #111a2e; color: #e2e8f0; selection-background-color: {accent};
                selection-color: #0b1120;
            }}
            QPushButton {{
                background: #1a2540; color: #e2e8f0; border: 1px solid #2a3858;
                border-radius: 8px; padding: 6px 14px; font-weight: 600;
            }}
            QPushButton:hover {{ border: 1px solid {accent}; }}
            QPushButton:default {{ background: {accent}; color: #0b1120; border: none; }}
            QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px;
                border: 1px solid #334155; background: #111a2e; }}
            QCheckBox::indicator:checked {{ background: {accent}; border: 1px solid {accent}; }}
            QSlider::groove:horizontal {{ height: 4px; background: #243049; border-radius: 2px; }}
            QSlider::handle:horizontal {{ background: {accent}; width: 14px; margin: -5px 0;
                border-radius: 7px; }}
            """
        )

        layout = QVBoxLayout(self)
        tabs = QTabWidget(self)
        tabs.addTab(self._build_provider_tab(), "Provider & Screen")
        tabs.addTab(self._build_behavior_tab(), "Behavior")
        tabs.addTab(self._build_voice_tab(), "Voice")
        tabs.addTab(self._build_safety_tab(), "Safety & Privacy")
        tabs.addTab(self._build_appearance_tab(), "Appearance")
        tabs.addTab(self._build_macros_schedules_tab(), "Macros & Schedules")
        tabs.addTab(self._build_memory_updates_tab(), "Memory & Updates")
        layout.addWidget(tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._on_provider_changed(initial=True)
        self._refresh_models()

    def _build_provider_tab(self) -> QWidget:
        tab = QWidget(self)
        outer = QVBoxLayout(tab)

        top_form = QFormLayout()
        provider_row = QHBoxLayout()
        self.provider_combo = QComboBox(tab)
        for key, label in (
            ("ollama", "Ollama — Local / Remote Vision Server"),
            ("openai", "OpenAI — Codex CLI (codex exec)"),
            ("devin", "Devin — devin CLI (ACP / --print)"),
            ("gemini", "Google — Gemini CLI (gemini --acp / -p)"),
            ("anthropic", "Anthropic — Claude Code CLI (claude -p)"),
            ("custom-cli", "Custom Coding CLI (ACP or Headless)"),
        ):
            self.provider_combo.addItem(label, key)

        selected_provider = "devin" if self._config.provider == "devin-fed" else self._config.provider
        p_idx = self.provider_combo.findData(selected_provider)
        if p_idx >= 0:
            self.provider_combo.setCurrentIndex(p_idx)
        self.provider_combo.currentIndexChanged.connect(lambda _idx: self._on_provider_changed(False))

        test_btn = QPushButton("Test & Refresh", tab)
        test_btn.clicked.connect(self._refresh_models)
        provider_row.addWidget(self.provider_combo, stretch=1)
        provider_row.addWidget(test_btn)
        top_form.addRow("Backend Provider:", provider_row)

        self.conn_status = QLabel("Click 'Test & Refresh' to verify provider connection.", tab)
        self.conn_status.setWordWrap(True)
        top_form.addRow("Status:", self.conn_status)
        outer.addLayout(top_form)

        self.provider_stack = QStackedWidget(tab)
        self.provider_stack.addWidget(self._build_ollama_pane())
        self.provider_stack.addWidget(self._build_cli_pane())
        outer.addWidget(self.provider_stack)

        screen_form = QFormLayout()
        self.monitor_combo = QComboBox(tab)
        for m in self._monitors:
            self.monitor_combo.addItem(f"Display {m.index} ({m.width}×{m.height})", m.index)
        idx = self.monitor_combo.findData(self._config.monitor_index)
        if idx >= 0:
            self.monitor_combo.setCurrentIndex(idx)
        screen_form.addRow("Target Monitor:", self.monitor_combo)

        from ..window_lock import list_open_windows

        self.locked_window_combo = QComboBox(tab)
        self.locked_window_combo.setEditable(True)
        self.locked_window_combo.addItem("", "")
        for title, _b in list_open_windows()[:25]:
            self.locked_window_combo.addItem(title, title)
        self.locked_window_combo.setEditText(self._config.locked_window)
        self.locked_window_combo.lineEdit().setPlaceholderText(
            "Leave empty for full monitor (or type e.g. 'Discord' to lock to one window)"
        )
        screen_form.addRow("Window Lock:", self.locked_window_combo)

        self.grid_check = QCheckBox(
            "Overlay 0-1000 coordinate grid on images sent to the model (improves click accuracy)",
            tab,
        )
        self.grid_check.setChecked(self._config.show_coordinate_grid)
        screen_form.addRow("Grounding:", self.grid_check)

        self.capture_width_spin = QSpinBox(tab)
        self.capture_width_spin.setRange(640, 2560)
        self.capture_width_spin.setSingleStep(128)
        self.capture_width_spin.setValue(self._config.capture_max_width)
        self.capture_width_spin.setSuffix(" px")
        screen_form.addRow("Max Capture Width:", self.capture_width_spin)
        outer.addLayout(screen_form)

        return tab

    def _build_ollama_pane(self) -> QWidget:
        pane = QWidget(self)
        form = QFormLayout(pane)

        self.url_edit = QLineEdit(self._config.ollama_url, pane)
        form.addRow("Ollama URL:", self.url_edit)

        self.model_combo = QComboBox(pane)
        self.model_combo.setEditable(True)
        self.model_combo.setEditText(self._config.model)
        form.addRow("Ollama Vision Model:", self.model_combo)

        rec_lines = "\n".join(
            f"• ollama pull {name} — {desc}" for name, desc in RECOMMENDED_VISION_MODELS[:3]
        )
        rec_label = QLabel(f"Recommended local vision models:\n{rec_lines}", pane)
        rec_label.setWordWrap(True)
        rec_label.setStyleSheet("color: #64748b; font-size: 11px;")
        form.addRow("", rec_label)
        return pane

    def _build_cli_pane(self) -> QWidget:
        pane = QWidget(self)
        form = QFormLayout(pane)

        # Keep legacy attribute aliases (`devin_binary_edit`, `devin_transport_combo`, `devin_model_combo`, `devin_config_edit`)
        self.devin_binary_edit = QLineEdit(pane)
        self.cli_binary_edit = self.devin_binary_edit
        form.addRow("CLI Binary:", self.devin_binary_edit)

        self.devin_transport_combo = QComboBox(pane)
        self.cli_transport_combo = self.devin_transport_combo
        self.devin_transport_combo.addItem("Auto (best mode for selected CLI)", "auto")
        self.devin_transport_combo.addItem("ACP over stdio (fast persistent JSON-RPC + native images)", "acp")
        self.devin_transport_combo.addItem("Headless / --print (codex exec, claude -p, gemini -p, devin --print)", "print")
        form.addRow("Transport:", self.devin_transport_combo)

        self.devin_model_combo = QComboBox(pane)
        self.cli_model_combo = self.devin_model_combo
        self.devin_model_combo.setEditable(True)
        form.addRow("CLI Model:", self.devin_model_combo)

        self.devin_config_edit = QLineEdit(pane)
        self.cli_config_edit = self.devin_config_edit
        form.addRow("Config Path (optional):", self.devin_config_edit)

        self.cli_hint_label = QLabel("", pane)
        self.cli_hint_label.setWordWrap(True)
        self.cli_hint_label.setStyleSheet("color: #64748b; font-size: 11px;")
        form.addRow("", self.cli_hint_label)
        return pane

    def _on_provider_changed(self, initial: bool = False) -> None:
        provider = self.provider_combo.currentData() or "ollama"
        if provider == "ollama":
            self.provider_stack.setCurrentIndex(0)
            return

        self.provider_stack.setCurrentIndex(1)
        defaults = CLI_PROVIDER_DEFAULTS.get(provider, {})

        binary = (
            self._config.cli.binary or defaults.get("binary", "")
            if initial
            else defaults.get("binary", "")
        )
        model = self._config.cli.model if initial else ""
        cfg_path = self._config.cli.config_path if initial else ""
        raw_t = self._config.cli.transport if initial else "auto"
        transport = "print" if raw_t == "headless" else raw_t
        cfg_placeholder = "Optional config path (auto-detected by CLI)"

        self.devin_binary_edit.setText(binary)
        self.devin_binary_edit.setPlaceholderText(defaults.get("binary") or "Path to coding CLI binary")
        self.devin_model_combo.setEditText(model)
        self.devin_model_combo.lineEdit().setPlaceholderText(
            f"Leave empty for default ({defaults.get('model_hint', 'CLI default')})"
        )
        self.devin_config_edit.setText(cfg_path)
        self.devin_config_edit.setPlaceholderText(cfg_placeholder)

        t_idx = self.devin_transport_combo.findData(transport)
        if t_idx >= 0:
            self.devin_transport_combo.setCurrentIndex(t_idx)
        self.cli_hint_label.setText(defaults.get("auth_hint", ""))

    def _build_behavior_tab(self) -> QWidget:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self.speed_combo = QComboBox(tab)
        for key, label in (
            ("deliberate", "Deliberate (slow cursor — easy to follow & catch mistakes)"),
            ("balanced", "Balanced (default)"),
            ("fast", "Fast (minimal pause between actions)"),
            ("turbo", "Turbo (instant cursor, clipboard paste, minimal delay)"),
        ):
            self.speed_combo.addItem(label, key)
        idx = self.speed_combo.findData(self._config.action_speed)
        if idx >= 0:
            self.speed_combo.setCurrentIndex(idx)
        form.addRow("Action Speed:", self.speed_combo)

        self.max_steps_spin = QSpinBox(tab)
        self.max_steps_spin.setRange(0, 5000)
        self.max_steps_spin.setSpecialValueText("Unlimited")
        self.max_steps_spin.setValue(self._config.max_steps_per_task)
        form.addRow("Max Steps / Task:", self.max_steps_spin)

        self.temp_spin = QDoubleSpinBox(tab)
        self.temp_spin.setRange(0.0, 1.5)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setValue(self._config.temperature)
        form.addRow("Temperature (Ollama):", self.temp_spin)

        dbg_row = QHBoxLayout()
        self.debug_mode_check = QCheckBox(
            "Advanced Debug Mode (verbose logs + save step screenshots/JSON)", tab
        )
        self.debug_mode_check.setChecked(self._config.debug_mode)
        open_dbg_btn = QPushButton("Open Folder", tab)
        open_dbg_btn.clicked.connect(self._open_debug_folder)
        dbg_row.addWidget(self.debug_mode_check, stretch=1)
        dbg_row.addWidget(open_dbg_btn)
        form.addRow("Diagnostics:", dbg_row)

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

        self.wake_word_check = QCheckBox(
            "Require wake word ('Hey Stratos') before acting", tab
        )
        self.wake_word_check.setChecked(self._config.voice.wake_word_enabled)
        form.addRow("Wake Word:", self.wake_word_check)

        self.discord_call_check = QCheckBox(
            "2-way Discord Call Mode (hear call audio & talk back live)", tab
        )
        self.discord_call_check.setChecked(self._config.voice.discord_call_mode)
        form.addRow("Discord Call:", self.discord_call_check)

        from ..tts import NEURAL_VOICE_PRESETS, list_input_devices, list_output_devices

        voice_row = QHBoxLayout()
        self.tts_voice_combo = QComboBox(tab)
        for v_id, v_label in NEURAL_VOICE_PRESETS:
            self.tts_voice_combo.addItem(v_label, v_id)
        v_idx = self.tts_voice_combo.findData(self._config.voice.tts_voice)
        if v_idx >= 0:
            self.tts_voice_combo.setCurrentIndex(v_idx)
        elif self._config.voice.tts_voice:
            self.tts_voice_combo.addItem(self._config.voice.tts_voice, self._config.voice.tts_voice)
            self.tts_voice_combo.setCurrentIndex(self.tts_voice_combo.count() - 1)
        preview_btn = QPushButton("Preview", tab)
        preview_btn.setToolTip("Hear a quick sample of the selected speaking voice")
        preview_btn.clicked.connect(self._preview_voice)
        voice_row.addWidget(self.tts_voice_combo, stretch=1)
        voice_row.addWidget(preview_btn)
        form.addRow("Speaking Voice:", voice_row)

        self.elevenlabs_key_edit = QLineEdit(tab)
        self.elevenlabs_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.elevenlabs_key_edit.setPlaceholderText(
            "Optional — only needed for ElevenLabs studio voices (or set ELEVENLABS_API_KEY)"
        )
        self.elevenlabs_key_edit.setText(self._config.voice.elevenlabs_api_key)
        form.addRow("ElevenLabs Key:", self.elevenlabs_key_edit)

        self.tts_device_combo = QComboBox(tab)
        self.tts_device_combo.addItem("Auto (VB-Cable / Virtual Mic if installed)", "")
        for _idx, dev_name in list_output_devices():
            self.tts_device_combo.addItem(dev_name, dev_name)
        idx = self.tts_device_combo.findData(self._config.voice.tts_output_device)
        if idx >= 0:
            self.tts_device_combo.setCurrentIndex(idx)
        elif self._config.voice.tts_output_device:
            self.tts_device_combo.addItem(
                self._config.voice.tts_output_device, self._config.voice.tts_output_device
            )
            self.tts_device_combo.setCurrentIndex(self.tts_device_combo.count() - 1)
        form.addRow("Discord Voice Output:", self.tts_device_combo)

        self.input_device_combo = QComboBox(tab)
        self.input_device_combo.addItem("Auto (Default mic, or Stereo Mix / Virtual Cable in Call Mode)", "")
        for _idx, dev_name in list_input_devices():
            self.input_device_combo.addItem(dev_name, dev_name)
        in_idx = self.input_device_combo.findData(self._config.voice.input_device_name)
        if in_idx >= 0:
            self.input_device_combo.setCurrentIndex(in_idx)
        elif self._config.voice.input_device_name:
            self.input_device_combo.addItem(
                self._config.voice.input_device_name, self._config.voice.input_device_name
            )
            self.input_device_combo.setCurrentIndex(self.input_device_combo.count() - 1)
        form.addRow("Listen Input Device:", self.input_device_combo)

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
            "Audio stays 100% on your machine. Say 'stop', 'stop stratos', or 'cancel' anytime to abort.\n"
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
            "Pause automatically when you start typing",
            tab,
        )
        self.human_takeover_check.setChecked(self._config.safety.pause_on_human_input)
        form.addRow("Human Priority:", self.human_takeover_check)

        self.mouse_pause_check = QCheckBox("Also pause when I move my mouse", tab)
        self.mouse_pause_check.setChecked(self._config.safety.pause_on_mouse_move)
        form.addRow("", self.mouse_pause_check)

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

        self.glow_check = QCheckBox("Show ambient screen-edge glow while STRATOS is active", tab)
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
        probe_cfg = self.updated_config()
        probe_cfg.request_timeout_s = 6.0
        target_combo = self.model_combo if probe_cfg.provider == "ollama" else self.devin_model_combo
        current_model = target_combo.currentText().strip()

        provider = create_provider(probe_cfg)
        try:
            ok, status = provider.health_check()
            self.conn_status.setText(status)
            if not ok:
                return
            models = provider.list_models()
            target_combo.clear()
            for m in models:
                target_combo.addItem(m.display_label, m.name)
            idx = target_combo.findData(current_model)
            if idx >= 0:
                target_combo.setCurrentIndex(idx)
            elif current_model:
                target_combo.setEditText(current_model)
        except ProviderError as exc:
            self.conn_status.setText(str(exc))
        finally:
            provider.close()

    def _selected_combo_value(self, combo: QComboBox, fallback: str) -> str:
        selected_data = combo.currentData()
        text_val = combo.currentText().strip()
        if selected_data is not None and combo.currentText() == combo.itemText(combo.currentIndex()):
            return str(selected_data)
        return text_val or fallback

    def updated_config(self) -> SkydiveConfig:
        cfg = self._config.model_copy(deep=True)
        cfg.provider = self.provider_combo.currentData() or "ollama"
        cfg.ollama_url = self.url_edit.text().strip() or "http://localhost:11434"
        cfg.model = self._selected_combo_value(self.model_combo, cfg.model)

        cli_bin = self.devin_binary_edit.text().strip()
        cli_transport_raw = str(self.devin_transport_combo.currentData() or "auto")
        cli_model = self._selected_combo_value(self.devin_model_combo, "")
        cli_cfg_path = self.devin_config_edit.text().strip()

        if cfg.provider == "devin-fed":
            cfg.devin.binary = cli_bin or "devin-fed"
            cfg.devin.transport = "print" if cli_transport_raw == "print" else "acp"
            cfg.devin.model = cli_model
            cfg.devin.config_path = cli_cfg_path
        elif cfg.provider != "ollama":
            cfg.cli.binary = cli_bin
            cfg.cli.transport = (
                "headless" if cli_transport_raw == "print" else cli_transport_raw  # type: ignore[assignment]
            )
            cfg.cli.model = cli_model
            cfg.cli.config_path = cli_cfg_path

        cfg.monitor_index = int(self.monitor_combo.currentData() or 1)
        cfg.locked_window = self.locked_window_combo.currentText().strip()
        cfg.show_coordinate_grid = self.grid_check.isChecked()
        cfg.capture_max_width = int(self.capture_width_spin.value())

        cfg.action_speed = self.speed_combo.currentData() or "balanced"
        cfg.max_steps_per_task = int(self.max_steps_spin.value())
        cfg.temperature = float(self.temp_spin.value())
        cfg.debug_mode = self.debug_mode_check.isChecked()
        cfg.custom_instructions = self.custom_instructions_edit.toPlainText().strip()

        cfg.voice.enabled = self.voice_enabled_check.isChecked()
        cfg.voice.wake_word_enabled = self.wake_word_check.isChecked()
        cfg.voice.discord_call_mode = self.discord_call_check.isChecked()
        cfg.voice.tts_voice = str(self.tts_voice_combo.currentData() or "")
        cfg.voice.elevenlabs_api_key = self.elevenlabs_key_edit.text().strip()
        cfg.voice.tts_output_device = str(self.tts_device_combo.currentData() or "")
        cfg.voice.input_device_name = str(self.input_device_combo.currentData() or "")
        cfg.voice.whisper_model = self.whisper_combo.currentText().strip() or "base.en"
        cfg.voice.vad_rms_threshold = float(self.vad_spin.value())
        cfg.voice.silence_duration_s = float(self.silence_spin.value())

        # Parse edited quick macros ("Label | Prompt")
        macros: list[dict[str, str]] = []
        for line in self.macros_edit.toPlainText().splitlines():
            if "|" in line:
                lbl, prm = line.split("|", 1)
                if lbl.strip() and prm.strip():
                    macros.append({"label": lbl.strip(), "prompt": prm.strip()})
        cfg.quick_macros = macros

        # Parse scheduled automations ("Name | 15m or 09:00 | Prompt")
        from ..config import ScheduledTask

        scheds: list[ScheduledTask] = []
        for line in self.schedules_edit.toPlainText().splitlines():
            parts = [p.strip() for p in line.split("|", 2)]
            if len(parts) == 3 and parts[0] and parts[2]:
                timing = parts[1].lower()
                interval_m = 0
                daily_t = ""
                if ":" in timing:
                    daily_t = timing
                else:
                    digits = "".join(ch for ch in timing if ch.isdigit())
                    if digits:
                        interval_m = max(1, min(1440, int(digits)))
                if interval_m > 0 or daily_t:
                    scheds.append(
                        ScheduledTask(
                            name=parts[0],
                            interval_minutes=interval_m,
                            daily_time=daily_t,
                            prompt=parts[2],
                        )
                    )
        cfg.scheduled_tasks = scheds

        cfg.safety.confirm_risky_actions = self.confirm_risky_check.isChecked()
        cfg.safety.pause_on_human_input = self.human_takeover_check.isChecked()
        cfg.safety.pause_on_mouse_move = self.mouse_pause_check.isChecked()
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

        cfg.updates.enabled = self.updates_enabled_check.isChecked()
        cfg.updates.auto_install = self.updates_auto_install_check.isChecked()
        cfg.updates.channel = self.updates_channel_combo.currentData() or "releases"

        # Persist edited long-term memory facts directly to disk.
        from ..memory import LongTermMemory

        mem = LongTermMemory()
        mem.clear()
        for line in self.memory_edit.toPlainText().splitlines():
            if line.strip():
                mem.add(line.strip())

        return cfg

    def _open_debug_folder(self) -> None:
        import os
        import platform
        import subprocess

        from ..debugger import default_debug_root

        folder = str(default_debug_root())
        if platform.system() == "Windows":
            os.startfile(folder)  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])

    def _preview_voice(self) -> None:
        from ..tts import SpeechEngine

        voice_id = str(self.tts_voice_combo.currentData() or "")
        eng = SpeechEngine(
            rate=self._config.voice.tts_rate,
            voice_name=voice_id,
            pitch=self._config.voice.tts_pitch,
            output_device="",
        )
        eng.speak("Hey there, I'm Stratos — ready when you are.", blocking=False)

    def _build_macros_schedules_tab(self) -> QWidget:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self.macros_edit = QTextEdit(tab)
        self.macros_edit.setPlaceholderText("One macro per line: Label | Prompt")
        self.macros_edit.setPlainText(
            "\n".join(
                f"{m.get('label', '')} | {m.get('prompt', '')}"
                for m in self._config.quick_macros
                if m.get("label") and m.get("prompt")
            )
        )
        self.macros_edit.setFixedHeight(130)
        form.addRow("Quick Macros:", self.macros_edit)

        self.schedules_edit = QTextEdit(tab)
        self.schedules_edit.setPlaceholderText(
            "One schedule per line: Name | 15m (or 09:00) | Prompt\n"
            "Example: Morning Check | 09:00 | Open Edge and check my messages"
        )
        sched_lines = []
        for t in self._config.scheduled_tasks:
            when = t.daily_time if t.daily_time else f"{t.interval_minutes}m"
            sched_lines.append(f"{t.name} | {when} | {t.prompt}")
        self.schedules_edit.setPlainText("\n".join(sched_lines))
        self.schedules_edit.setFixedHeight(130)
        form.addRow("Scheduled Tasks:", self.schedules_edit)

        return tab

    def _build_memory_updates_tab(self) -> QWidget:
        from .. import __version__
        from ..memory import LongTermMemory

        tab = QWidget(self)
        form = QFormLayout(tab)

        self.memory_edit = QTextEdit(tab)
        self.memory_edit.setPlaceholderText("One remembered fact per line (saved across restarts)...")
        self.memory_edit.setPlainText("\n".join(LongTermMemory().all_facts()))
        self.memory_edit.setFixedHeight(130)
        form.addRow("Long-Term Memory:", self.memory_edit)

        clear_mem_btn = QPushButton("Clear Memory", tab)
        clear_mem_btn.clicked.connect(lambda: self.memory_edit.clear())
        form.addRow("", clear_mem_btn)

        self.updates_enabled_check = QCheckBox("Check for STRATOS updates automatically", tab)
        self.updates_enabled_check.setChecked(self._config.updates.enabled)
        form.addRow("Auto-Update:", self.updates_enabled_check)

        self.updates_auto_install_check = QCheckBox(
            "Install updates automatically in the background", tab
        )
        self.updates_auto_install_check.setChecked(self._config.updates.auto_install)
        form.addRow("", self.updates_auto_install_check)

        self.updates_channel_combo = QComboBox(tab)
        self.updates_channel_combo.addItem("Stable Releases (recommended)", "releases")
        self.updates_channel_combo.addItem("Main Branch (latest commits)", "main")
        ch_idx = self.updates_channel_combo.findData(self._config.updates.channel)
        if ch_idx >= 0:
            self.updates_channel_combo.setCurrentIndex(ch_idx)
        form.addRow("Update Channel:", self.updates_channel_combo)

        check_row = QHBoxLayout()
        check_btn = QPushButton("Check Now", tab)
        check_btn.clicked.connect(self._check_updates_now)
        self.update_status_label = QLabel(f"Installed version: v{__version__}", tab)
        self.update_status_label.setWordWrap(True)
        check_row.addWidget(check_btn)
        check_row.addWidget(self.update_status_label, stretch=1)
        form.addRow("Version:", check_row)

        return tab

    def _check_updates_now(self) -> None:
        from .. import __version__
        from ..updater import AutoUpdater

        self.update_status_label.setText("Checking for updates...")
        cfg_up = self._config.updates.model_copy(
            update={"channel": self.updates_channel_combo.currentData() or "releases"}
        )
        try:
            with AutoUpdater(cfg_up, __version__) as updater:
                info = updater.check_for_updates(force=True)
            self.update_status_label.setText(info.summary_line)
        except Exception as exc:
            self.update_status_label.setText(f"Update check failed: {exc}")
