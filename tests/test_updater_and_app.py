from __future__ import annotations

import httpx

from skydive_ollama.config import UpdateConfig
from skydive_ollama.desktop_app import install_desktop_app, uninstall_desktop_app
from skydive_ollama.models import parse_agent_decision
from skydive_ollama.updater import AutoUpdater, is_newer_version


def test_version_compare():
    assert is_newer_version("0.3.0", "0.2.0")
    assert not is_newer_version("0.2.0", "0.2.0")
    assert is_newer_version("v1.0.0", "0.9.9")


def test_release_check_detects_update():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tag_name": "v9.0.0", "prerelease": False, "draft": False,
                "html_url": "https://github.com/x/y/releases/v9.0.0", "body": "", "assets": [],
                "tarball_url": "https://github.com/x/y/tarball/v9.0.0",
            },
        )

    up = AutoUpdater(UpdateConfig(), "0.3.0", transport=httpx.MockTransport(handler), detect_git=False)
    info = up.check_for_updates(force=True)
    assert info.available and info.latest_version == "9.0.0"


def test_desktop_launcher_linux(tmp_path):
    created = install_desktop_app(home=tmp_path, platform="linux")
    desktop = tmp_path / ".local/share/applications/stratos.desktop"
    assert desktop in created and "skydive_ollama.cli" in desktop.read_text()
    assert uninstall_desktop_app(home=tmp_path, platform="linux")
    assert not desktop.exists()


def test_extra_actions_parse():
    d = parse_agent_decision(
        '{"status":"act","action":{"type":"click","x":10,"y":10},'
        '"extra_actions":[{"type":"type_text","text":"hi"}]}'
    )
    assert len(d.all_actions()) == 2


def test_flat_shorthand_action_parsing():
    d1 = parse_agent_decision('```json\n{"action": "click", "coordinate": [450, 915]}\n```')
    assert d1.action.type == "click" and d1.action.x == 450 and d1.action.y == 915

    d2 = parse_agent_decision('{"action": "double_click", "coordinates": [120, 340]}')
    assert d2.action.type == "click" and d2.action.clicks == 2 and d2.action.x == 120

    d3 = parse_agent_decision('{"action": "hotkey", "key": "ctrl+l"}')
    assert d3.action.type == "press_key" and d3.action.keys == ["ctrl", "l"]


def test_speak_and_open_url_actions(monkeypatch):
    from skydive_ollama.config import SPEED_PROFILES
    from skydive_ollama.executor import DesktopExecutor
    from skydive_ollama.models import ActionSpec, MonitorBounds

    spoken: list[str] = []

    class _FakeSpeech:
        def speak(self, text: str, blocking: bool = True) -> bool:
            spoken.append(text)
            return True

    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)

    mon = MonitorBounds(index=1, left=0, top=0, width=1000, height=1000)
    exe = DesktopExecutor(speech=_FakeSpeech())

    out_speak, _ = exe.execute(ActionSpec(type="speak", text="Hey everyone"), mon, SPEED_PROFILES["turbo"])
    assert spoken == ["Hey everyone"] and "Spoke aloud" in out_speak

    out_url, _ = exe.execute(ActionSpec(type="open_url", url="https://meet.new"), mon, SPEED_PROFILES["turbo"])
    assert opened == ["https://meet.new"] and "Opened" in out_url

    out_bad, _ = exe.execute(ActionSpec(type="open_url", url="file:///etc/passwd"), mon, SPEED_PROFILES["turbo"])
    assert "Blocked" in out_bad and len(opened) == 1


def test_generate_image_and_copy_paste(monkeypatch, tmp_path):
    from skydive_ollama.config import SPEED_PROFILES
    from skydive_ollama.executor import DesktopExecutor
    from skydive_ollama.models import ActionSpec, MonitorBounds

    events: list[tuple] = []

    class _FakeBackend:
        def move_to(self, x: int, y: int, duration: float) -> None:
            events.append(("move", x, y))

        def click(self, x: int, y: int, button: str, clicks: int, interval: float = 0.045) -> None:
            events.append(("click", x, y))

        def drag_to(self, *a, **kw) -> None:
            pass

        def type_text(self, *a, **kw) -> None:
            pass

        def press_keys(self, keys: list[str]) -> None:
            events.append(("keys", keys))

        def scroll(self, *a, **kw) -> None:
            pass

    fake_png = tmp_path / "cat.png"
    fake_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr("skydive_ollama.executor.time.sleep", lambda _s: None)
    monkeypatch.setattr(
        "skydive_ollama.image_gen.generate_image_file", lambda _p: (fake_png, "pollinations")
    )
    monkeypatch.setattr("skydive_ollama.image_gen.copy_image_to_clipboard", lambda _p: True)

    mon = MonitorBounds(index=1, left=0, top=0, width=1000, height=1000)
    exe = DesktopExecutor(backend=_FakeBackend())

    out, xy = exe.execute(
        ActionSpec(type="generate_image", text="a neon cyber cat", x=500, y=900, press_enter=True),
        mon,
        SPEED_PROFILES["turbo"],
    )
    assert "pasted, and sent" in out and xy == (500, 900)
    assert any(e[0] == "keys" and e[1][-1] == "v" for e in events)
    assert any(e[0] == "keys" and e[1] == ["enter"] for e in events)

    events.clear()
    out_copy, _ = exe.execute(ActionSpec(type="copy"), mon, SPEED_PROFILES["turbo"])
    assert any(e[0] == "keys" and e[1][-1] == "c" for e in events)
    assert "Copy" in out_copy or "Copied" in out_copy

    events.clear()
    out_paste, _ = exe.execute(
        ActionSpec(type="paste", x=200, y=300, press_enter=True), mon, SPEED_PROFILES["turbo"]
    )
    assert "Pasted" in out_paste
    assert any(e[0] == "keys" and e[1][-1] == "v" for e in events)
    assert any(e[0] == "keys" and e[1] == ["enter"] for e in events)


def test_memory_uia_and_power_actions(tmp_path):
    from skydive_ollama.config import SPEED_PROFILES, SafetyConfig
    from skydive_ollama.executor import DesktopExecutor
    from skydive_ollama.memory import LongTermMemory
    from skydive_ollama.models import ActionSpec, AgentDecision, MonitorBounds
    from skydive_ollama.safety import evaluate_action_safety
    from skydive_ollama.tts import NEURAL_VOICE_PRESETS
    from skydive_ollama.uia import _norm_elements

    # Neural voice presets include Ava default
    assert any(vid == "en-US-AvaMultilingualNeural" for vid, _ in NEURAL_VOICE_PRESETS)

    # Long-term memory persists across instances
    mem_path = tmp_path / "memory.json"
    mem = LongTermMemory(path=mem_path)
    mon = MonitorBounds(index=1, left=0, top=0, width=1000, height=1000)
    exe = DesktopExecutor(memory=mem)
    out, _ = exe.execute(
        ActionSpec(type="remember", text="Alek is on Discord"), mon, SPEED_PROFILES["turbo"]
    )
    assert "Saved to long-term memory" in out
    reloaded = LongTermMemory(path=mem_path)
    assert "Alek is on Discord" in reloaded.all_facts()

    # UIA coordinate normalization
    els = _norm_elements([{"t": "Button", "n": "Call", "x": 500, "y": 250}], mon, max_elements=10)
    assert els == ['Button "Call" at (500, 250)']

    # run_command executes and is gated in act mode / auto-approved in cyco mode
    cmd_out, _ = exe.execute(
        ActionSpec(type="run_command", text="echo stratos_ok"), mon, SPEED_PROFILES["turbo"]
    )
    assert "stratos_ok" in cmd_out
    dec = AgentDecision(status="Run", action=ActionSpec(type="run_command", text="echo hi"))
    assert evaluate_action_safety(dec, "act", SafetyConfig(confirm_risky_actions=True)).requires_confirmation
    assert not evaluate_action_safety(dec, "cyco", SafetyConfig(confirm_risky_actions=True)).requires_confirmation


def test_wake_word_and_file_tools(tmp_path):
    from skydive_ollama.config import SPEED_PROFILES, SafetyConfig
    from skydive_ollama.executor import DesktopExecutor
    from skydive_ollama.models import ActionSpec, AgentDecision, MonitorBounds
    from skydive_ollama.safety import evaluate_action_safety
    from skydive_ollama.voice import extract_wake_command

    assert extract_wake_command("Hey Stratos, open Discord", ["hey stratos", "stratos"]) == "open Discord"
    assert extract_wake_command("just chatting with friends", ["hey stratos", "stratos"]) is None

    mon = MonitorBounds(index=1, left=0, top=0, width=1000, height=1000)
    exe = DesktopExecutor()
    note = tmp_path / "notes.txt"

    out_w, _ = exe.execute(
        ActionSpec(type="write_file", path=str(note), text="hello stratos"),
        mon,
        SPEED_PROFILES["turbo"],
    )
    assert "Wrote" in out_w

    out_r, _ = exe.execute(
        ActionSpec(type="read_file", path=str(note)), mon, SPEED_PROFILES["turbo"]
    )
    assert "hello stratos" in out_r

    out_l, _ = exe.execute(
        ActionSpec(type="list_files", path=str(tmp_path)), mon, SPEED_PROFILES["turbo"]
    )
    assert "notes.txt" in out_l

    w_dec = AgentDecision(status="Write", action=ActionSpec(type="write_file", path=str(note), text="x"))
    assert evaluate_action_safety(w_dec, "act", SafetyConfig(confirm_risky_actions=True)).requires_confirmation
    assert not evaluate_action_safety(w_dec, "cyco", SafetyConfig(confirm_risky_actions=True)).requires_confirmation
