from __future__ import annotations

from datetime import datetime

from PIL import Image

from skydive_ollama.config import ScheduledTask, SkydiveConfig
from skydive_ollama.models import MonitorBounds
from skydive_ollama.scheduler import TaskScheduler
from skydive_ollama.tts import NEURAL_VOICE_PRESETS
from skydive_ollama.ui.overlay import ScreenOverlayWindow
from skydive_ollama.ui.settings_dialog import SettingsDialog
from skydive_ollama.window_lock import crop_to_window


def test_window_lock_crop_and_bounds():
    mon = MonitorBounds(index=1, left=0, top=0, width=1000, height=500)
    img = Image.new("RGB", (1000, 500), (10, 20, 30))
    win = MonitorBounds(index=0, left=200, top=100, width=400, height=200)
    cropped, bounds = crop_to_window(img, mon, win)
    assert cropped.size == (400, 200)
    assert (bounds.left, bounds.top, bounds.width, bounds.height) == (200, 100, 400, 200)


def test_task_scheduler_interval_and_daily():
    tasks = [
        ScheduledTask(name="Poll", prompt="Check build", interval_minutes=10),
        ScheduledTask(name="Morning", prompt="Open Edge", daily_time="09:00"),
    ]
    sched = TaskScheduler(get_tasks=lambda: tasks, is_busy=lambda: False, on_trigger=lambda _t: None)

    # First tick arms interval timer; daily fires at 09:00
    due1 = sched.check_due(now_ts=1000.0, now_dt=datetime(2026, 12, 24, 9, 0))
    assert [t.name for t in due1] == ["Morning"]

    # Same minute doesn't double-fire daily
    due2 = sched.check_due(now_ts=1030.0, now_dt=datetime(2026, 12, 24, 9, 0))
    assert due2 == []

    # After 10 minutes (600s), interval task fires
    due3 = sched.check_due(now_ts=1601.0, now_dt=datetime(2026, 12, 24, 9, 10))
    assert [t.name for t in due3] == ["Poll"]


def test_overlay_debug_hud_and_studio_voices(qtbot):
    assert any("ElevenLabs" in lbl for _id, lbl in NEURAL_VOICE_PRESETS)
    assert any("Kokoro" in lbl for _id, lbl in NEURAL_VOICE_PRESETS)

    mon = MonitorBounds(index=1, left=0, top=0, width=800, height=600)
    ov = ScreenOverlayWindow(mon)
    qtbot.addWidget(ov)
    ov.set_debug_hud([(100, 100, 200, 50, "Button: Send")], [(300, 300, 150, 40)], "DBG Step 1 | llm=120ms")
    ov.grab()  # Exercises _draw_debug_hud paint path cleanly
    ov.clear_debug_hud()
    assert not ov._debug_boxes and not ov._debug_hud_text


def test_settings_dialog_saves_window_lock_macros_and_schedules(qtbot):
    cfg = SkydiveConfig()
    dlg = SettingsDialog(cfg, [MonitorBounds(index=1, left=0, top=0, width=1920, height=1080)])
    qtbot.addWidget(dlg)

    dlg.locked_window_combo.setEditText("Discord")
    dlg.elevenlabs_key_edit.setText("el_test_key")
    dlg.macros_edit.setPlainText("Say Hi | Speak hello on voice")
    dlg.schedules_edit.setPlainText("Check | 15m | Check Discord\nStandup | 09:30 | Open Meet")

    out = dlg.updated_config()
    assert out.locked_window == "Discord"
    assert out.voice.elevenlabs_api_key == "el_test_key"
    assert out.quick_macros == [{"label": "Say Hi", "prompt": "Speak hello on voice"}]
    assert len(out.scheduled_tasks) == 2
    assert out.scheduled_tasks[0].interval_minutes == 15
    assert out.scheduled_tasks[1].daily_time == "09:30"
