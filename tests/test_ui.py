"""Headless Qt UI tests for SkydivePanel, ScreenOverlayWindow, and SettingsDialog."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from skydive_ollama.config import SkydiveConfig
from skydive_ollama.models import MonitorBounds, OverlayAnnotation
from skydive_ollama.ui.overlay import ScreenOverlayWindow
from skydive_ollama.ui.panel import SkydivePanel
from skydive_ollama.ui.settings_dialog import SettingsDialog


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_panel_signals_and_approval_banner() -> None:
    _ensure_qapp()
    cfg = SkydiveConfig(model="qwen3-vl:8b")
    panel = SkydivePanel(cfg)

    submitted: list[str] = []
    modes: list[str] = []
    panel.instruction_submitted.connect(submitted.append)
    panel.mode_changed.connect(modes.append)

    panel.input_field.setText("Show me where Export is")
    panel._submit_input()
    assert submitted == ["Show me where Export is"]
    assert panel.input_field.text() == ""

    panel._select_mode("guide")
    assert modes == ["guide"]

    panel.set_agent_state("acting", "Clicking Export")
    assert panel.stop_btn.isHidden() is False
    assert panel.status_label.text() == "Clicking Export"

    panel.show_approval_request("Click Send", "About to send email")
    assert panel.approval_frame.isHidden() is False
    panel._on_approve()
    assert panel.approval_frame.isHidden() is True
    panel.close()


def test_overlay_annotations_and_dismissible_notes() -> None:
    _ensure_qapp()
    mon = MonitorBounds(index=1, left=0, top=0, width=1280, height=720)
    overlay = ScreenOverlayWindow(monitor=mon)
    counts: list[int] = []
    overlay.annotations_changed.connect(counts.append)

    overlay.add_annotation(OverlayAnnotation(kind="point", x=200, y=300, label="Click me"))
    overlay.add_annotation(
        OverlayAnnotation(kind="highlight", x=500, y=500, width=200, height=100, shape="circle")
    )
    note = OverlayAnnotation(kind="note", x=700, y=200, text="Remember to save!")
    overlay.add_annotation(note)
    overlay.show_cursor_target(400, 400, "Clicking Save")

    assert overlay.annotation_count() == 3
    assert note.id in overlay._note_widgets

    overlay.remove_annotation(note.id)
    assert overlay.annotation_count() == 2
    assert note.id not in overlay._note_widgets

    overlay.clear_annotations()
    assert overlay.annotation_count() == 0
    assert counts[-1] == 0
    overlay.close()


def test_settings_dialog_updates_config() -> None:
    _ensure_qapp()
    cfg = SkydiveConfig(ollama_url="http://127.0.0.1:1", model="qwen3-vl:8b")
    mon = [MonitorBounds(index=1, left=0, top=0, width=1920, height=1080)]
    dlg = SettingsDialog(cfg, mon)

    dlg.url_edit.setText("http://gpu-box:11434")
    dlg.model_combo.setEditText("qwen3.8:27b")
    dlg.custom_instructions_edit.setPlainText("Prefer Firefox.")
    dlg.confirm_risky_check.setChecked(False)

    updated = dlg.updated_config()
    assert updated.ollama_url == "http://gpu-box:11434"
    assert updated.model == "qwen3.8:27b"
    assert updated.custom_instructions == "Prefer Firefox."
    assert updated.safety.confirm_risky_actions is False

    # Ensure Devin-Fed is not exposed in the UI dropdown; switch to Devin CLI
    assert dlg.provider_combo.findData("devin-fed") == -1
    for i in range(dlg.provider_combo.count()):
        assert "devin-fed" not in dlg.provider_combo.itemText(i).lower()
        assert "federal" not in dlg.provider_combo.itemText(i).lower()

    devin_idx = dlg.provider_combo.findData("devin")
    assert devin_idx >= 0
    dlg.provider_combo.setCurrentIndex(devin_idx)
    dlg.cli_binary_edit.setText("/usr/local/bin/devin")
    dlg.cli_model_combo.setEditText("claude-opus-4-6")
    print_idx = dlg.cli_transport_combo.findData("print")
    dlg.cli_transport_combo.setCurrentIndex(print_idx)

    updated_devin = dlg.updated_config()
    assert updated_devin.provider == "devin"
    assert updated_devin.cli.binary == "/usr/local/bin/devin"
    assert updated_devin.cli.model == "claude-opus-4-6"
    assert updated_devin.cli.transport == "headless"
    dlg.close()
