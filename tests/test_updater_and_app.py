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
