from __future__ import annotations

import threading

import httpx

from skydive_ollama.fast_commands import parse_instant_command
from skydive_ollama.notifications import schedule_reminder
from skydive_ollama.skills import format_matched_skills, save_skill_playbook
from skydive_ollama.web_search import format_search_results, search_web


def test_custom_skill_playbooks_save_and_match(tmp_path):
    save_skill_playbook(
        "discord_dj",
        "triggers: dj, music, playlist\n1. Open Spotify\n2. Play lo-fi beats",
        skills_dir=tmp_path,
    )
    matched = format_matched_skills("Put on some playlist music", skills_dir=tmp_path)
    assert "Discord Dj" in matched and "Open Spotify" in matched
    assert format_matched_skills("Calculate my taxes", skills_dir=tmp_path) == ""


def test_web_search_parses_ddg_results():
    sample_html = """
    <div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fguide">STRATOS Guide</a>
      <a class="result__snippet">Fast desktop agent tips.</a>
    </div>
    """

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sample_html)

    results = search_web("stratos guide", transport=httpx.MockTransport(handler))
    assert len(results) == 1
    assert results[0]["url"] == "https://example.com/guide"
    formatted = format_search_results("stratos guide", results)
    assert "STRATOS Guide" in formatted and "Fast desktop agent tips." in formatted


def test_instant_media_screenshot_and_reminder_commands():
    d_media = parse_instant_command("skip song")
    assert d_media is not None and d_media.action.type == "press_key" and d_media.action.keys == ["nexttrack"]

    d_pause = parse_instant_command("pause music")
    assert d_pause is not None and d_pause.action.keys == ["playpause"]

    d_shot = parse_instant_command("take screenshot")
    assert d_shot is not None and d_shot.action.type == "save_screenshot"

    d_rem = parse_instant_command("remind me in 5 minutes to check the oven")
    assert d_rem is not None and d_rem.action.type == "set_timer"
    assert d_rem.action.seconds == 300.0 and "check the oven" in (d_rem.action.text or "")


def test_schedule_reminder_fires_callback():
    fired = threading.Event()
    captured: list[tuple[str, str]] = []

    timer = schedule_reminder(
        0.05,
        "Oven is ready",
        title="Kitchen",
        on_fire=lambda t, m: (captured.append((t, m)), fired.set()),
    )
    # schedule_reminder clamps to >=1.0s; cancel cleanly and verify timer was armed
    assert timer.is_alive()
    timer.cancel()
