"""Tests for Devin-Fed CLI integration (ACP JSON-RPC stdio, --print mode, auth, models)."""

from __future__ import annotations

import base64
import stat
import sys
import textwrap
import threading
from pathlib import Path

import pytest
from PIL import Image

from skydive_ollama.agent import AgentCallbacks, SkydiveAgent
from skydive_ollama.capture import ScreenCapturer
from skydive_ollama.config import DevinFedConfig, SkydiveConfig
from skydive_ollama.devin_client import DevinFedClient, DevinFedError, parse_devin_models_output
from skydive_ollama.executor import DesktopExecutor
from skydive_ollama.models import MonitorBounds
from skydive_ollama.providers import create_provider


class _FakeCaptureBackend:
    def __init__(self) -> None:
        self.bounds = MonitorBounds(index=1, left=0, top=0, width=1000, height=500)

    def list_monitors(self) -> list[MonitorBounds]:
        return [self.bounds]

    def grab_monitor(self, _monitor_index: int) -> tuple[Image.Image, MonitorBounds]:
        return Image.new("RGB", (self.bounds.width, self.bounds.height), (40, 80, 120)), self.bounds


class _FakeDesktopBackend:
    def move_to(self, x: int, y: int, duration: float) -> None: ...
    def click(self, x: int, y: int, button: str, clicks: int, interval: float = 0.045) -> None: ...
    def drag_to(self, x: int, y: int, to_x: int, to_y: int, duration: float, button: str) -> None: ...
    def type_text(self, text: str, interval: float, press_enter: bool, use_paste: bool = False) -> None: ...
    def press_keys(self, keys: list[str]) -> None: ...
    def scroll(self, x: int, y: int, dx: int, dy: int, move_duration: float = 0.04) -> None: ...


def _create_mock_devin_fed(tmp_path: Path, authenticated: bool = True) -> Path:
    """Create a real executable mock `devin-fed` CLI implementing --version, auth, models, acp, and --print."""
    script = tmp_path / "devin-fed"
    code = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import sys
        from pathlib import Path

        args = sys.argv[1:]
        if "--version" in args:
            print("devin-fed 3.1.0-fed")
            sys.exit(0)

        if args[:2] == ["auth", "status"]:
            if {authenticated!r}:
                print("Authenticated as user@agency.gov (Federal)")
                sys.exit(0)
            print("Not logged in", file=sys.stderr)
            sys.exit(1)

        if args[:2] == ["models", "list"]:
            print(json.dumps([
                {{"id": "claude-opus-4-6", "display_name": "Claude Opus 4.6", "family": "Claude"}},
                {{"id": "swe-1.6", "display_name": "SWE-1.6", "family": "Cognition"}},
            ]))
            sys.exit(0)

        if args and args[0] == "acp":
            session_counter = 0
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                method = msg.get("method")
                req_id = msg.get("id")
                params = msg.get("params") or {{}}

                if method == "initialize":
                    resp = {{
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {{
                            "protocolVersion": 1,
                            "agentCapabilities": {{"promptCapabilities": {{"image": True}}}},
                        }},
                    }}
                    print(json.dumps(resp), flush=True)
                elif method == "session/new":
                    session_counter += 1
                    resp = {{
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {{"sessionId": f"fed-sess-{{session_counter}}"}},
                    }}
                    print(json.dumps(resp), flush=True)
                elif method == "session/prompt":
                    blocks = params.get("prompt") or []
                    has_image = any(b.get("type") == "image" and b.get("data") for b in blocks)
                    assert has_image, "Expected base64 image block in ACP prompt"

                    # Send a permission request first to confirm Skydive safely rejects host tools
                    perm_req = {{
                        "jsonrpc": "2.0",
                        "id": "perm-1",
                        "method": "session/request_permission",
                        "params": {{
                            "options": [
                                {{"optionId": "allow_once", "kind": "allow_once"}},
                                {{"optionId": "reject_once", "kind": "reject_once"}},
                            ]
                        }},
                    }}
                    print(json.dumps(perm_req), flush=True)
                    perm_resp = json.loads(sys.stdin.readline())
                    assert perm_resp["result"]["outcome"]["optionId"] == "reject_once"

                    decision = {{
                        "thought": "Saw the screen via ACP image block.",
                        "status": "Pointing to Save",
                        "message": "Found Save via Devin-Fed ACP.",
                        "risk_level": "safe",
                        "action": {{"type": "point", "x": 320, "y": 180, "label": "Save"}},
                    }}
                    payload = json.dumps(decision)
                    half = len(payload) // 2
                    for chunk in (payload[:half], payload[half:]):
                        upd = {{
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {{
                                "sessionId": params.get("sessionId"),
                                "update": {{
                                    "sessionUpdate": "agent_message_chunk",
                                    "content": {{"type": "text", "text": chunk}},
                                }},
                            }},
                        }}
                        print(json.dumps(upd), flush=True)

                    done = {{
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {{"stopReason": "end_turn"}},
                    }}
                    print(json.dumps(done), flush=True)
            sys.exit(0)

        if "--print" in args:
            p_idx = args.index("--prompt-file") + 1
            prompt_text = Path(args[p_idx]).read_text(encoding="utf-8")
            assert "latest_screen.jpg" in prompt_text
            # Verify the screenshot file actually exists on disk
            for token in prompt_text.split():
                if token.endswith("latest_screen.jpg"):
                    assert Path(token).is_file()
            decision = {{
                "thought": "Analyzed frame via --print mode.",
                "status": "Clicking Submit",
                "message": None,
                "risk_level": "safe",
                "action": {{"type": "click", "x": 600, "y": 400, "button": "left", "clicks": 1}},
            }}
            print(json.dumps(decision))
            sys.exit(0)

        print(f"Unexpected args: {{args}}", file=sys.stderr)
        sys.exit(2)
        """
    )
    script.write_text(code, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_parse_devin_models_output_formats() -> None:
    json_list = parse_devin_models_output('[{"id": "opus", "display_name": "Claude Opus"}]')
    assert len(json_list) == 1
    assert json_list[0].name == "opus"
    assert "Claude Opus" in json_list[0].display_label

    grouped = parse_devin_models_output('{"Cognition": [{"slug": "swe-1.6"}]}')
    assert grouped[0].name == "swe-1.6"
    assert grouped[0].family == "Cognition"

    plain = parse_devin_models_output("Available models:\n• claude-sonnet-4-6\n• swe-1.6\n")
    assert [m.name for m in plain] == ["claude-sonnet-4-6", "swe-1.6"]


def test_devin_fed_health_models_and_acp_transport(tmp_path: Path) -> None:
    mock_bin = _create_mock_devin_fed(tmp_path, authenticated=True)
    fake_img = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")

    with DevinFedClient(binary=str(mock_bin), transport="acp", default_model="claude-opus-4-6") as client:
        ok, status = client.health_check()
        assert ok is True
        assert "devin-fed 3.1.0-fed" in status
        assert "ACP" in status

        models = client.list_models()
        assert [m.name for m in models] == ["claude-opus-4-6", "swe-1.6"]

        decision = client.chat_decision(
            model="claude-opus-4-6",
            messages=[
                {"role": "system", "content": "You are Skydive."},
                {"role": "user", "content": "Show me Save", "images": [fake_img]},
            ],
        )
        assert decision.action.type == "point"
        assert decision.action.x == 320
        assert decision.action.label == "Save"

        # Resetting session creates a fresh session ID on the next call
        old_session = client._acp_session_id
        client.reset_session()
        client.chat_decision(
            model="claude-opus-4-6",
            messages=[{"role": "user", "content": "Again", "images": [fake_img]}],
        )
        assert client._acp_session_id != old_session


def test_devin_fed_unauthenticated_health_check(tmp_path: Path) -> None:
    mock_bin = _create_mock_devin_fed(tmp_path, authenticated=False)
    with DevinFedClient(binary=str(mock_bin), transport="acp") as client:
        ok, status = client.health_check()
        assert ok is False
        assert "auth login" in status


def test_devin_fed_print_transport(tmp_path: Path) -> None:
    mock_bin = _create_mock_devin_fed(tmp_path, authenticated=True)
    fake_img = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")

    with DevinFedClient(binary=str(mock_bin), transport="print") as client:
        decision = client.chat_decision(
            model="swe-1.6",
            messages=[
                {"role": "system", "content": "System instructions"},
                {"role": "user", "content": "Click submit", "images": [fake_img]},
            ],
        )
        assert decision.action.type == "click"
        assert decision.action.x == 600
        assert decision.action.y == 400


def test_devin_fed_missing_binary_raises() -> None:
    with DevinFedClient(binary="definitely-not-a-real-devin-fed-bin-xyz") as client:
        ok, msg = client.health_check()
        assert ok is False
        assert "not found" in msg
        with pytest.raises(DevinFedError):
            client.list_models()


def test_skydive_agent_end_to_end_with_devin_fed_provider(tmp_path: Path) -> None:
    mock_bin = _create_mock_devin_fed(tmp_path, authenticated=True)
    cfg = SkydiveConfig(
        provider="devin-fed",
        mode="guide",
        action_speed="fast",
        devin=DevinFedConfig(binary=str(mock_bin), transport="acp", model="claude-opus-4-6"),
    )
    provider = create_provider(cfg)
    annotations = []
    done = threading.Event()

    try:
        agent = SkydiveAgent(
            config=cfg,
            ollama=provider,
            capturer=ScreenCapturer(backend=_FakeCaptureBackend(), window_title_fn=lambda: "Editor"),
            executor=DesktopExecutor(backend=_FakeDesktopBackend()),
            callbacks=AgentCallbacks(
                on_annotation_added=annotations.append,
                on_state_changed=lambda st, _txt: done.set() if st == "idle" else None,
            ),
        )
        agent.submit_instruction("Show me where Save is")
        assert done.wait(timeout=5.0)
        assert len(annotations) == 1
        assert annotations[0].label == "Save"
    finally:
        provider.close()
