from __future__ import annotations

import httpx
from PIL import Image

from skydive_ollama.config import SkydiveConfig
from skydive_ollama.fast_commands import parse_instant_command
from skydive_ollama.http_provider import DirectHttpProvider
from skydive_ollama.mcp_server import StratosMcpServer
from skydive_ollama.memory import LongTermMemory
from skydive_ollama.telemetry import StepTiming, format_replay_table, record_step_timing
from skydive_ollama.uia import mask_image_regions


def test_instant_local_commands_and_repeat():
    d1 = parse_instant_command("scroll down")
    assert d1 is not None and d1.action.type == "scroll" and d1.action.dy < 0

    d2 = parse_instant_command("a little more", last_action=d1.action)
    assert d2 is not None and d2.action.type == "scroll" and d2.action.dy == d1.action.dy

    d3 = parse_instant_command("next tab")
    assert d3 is not None and d3.action.type == "press_key" and "tab" in d3.action.keys

    d4 = parse_instant_command("open discord")
    assert d4 is not None and d4.action.type == "open_app" and d4.action.text == "discord"

    d5 = parse_instant_command("go to meet.new")
    assert d5 is not None and d5.action.type == "open_url" and d5.action.url == "meet.new"

    d6 = parse_instant_command("type and send hello there")
    assert d6 is not None and d6.action.type == "type_text" and d6.action.press_enter is True

    # Complex multi-clause prompt should NOT match instant commands
    assert parse_instant_command("open discord and send alek a meme") is None


def test_direct_http_providers_gemini_and_openrouter():
    def gemini_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"thought":"ok","status":"Clicking","risk_level":"safe","action":{"type":"click","x":100,"y":200}}'
                                }
                            ]
                        }
                    }
                ]
            },
        )

    gem = DirectHttpProvider(
        "gemini-api", api_key="test-key", transport=httpx.MockTransport(gemini_handler)
    )
    dec = gem.chat_decision("gemini-3.5-flash-lite", [{"role": "user", "content": "hi", "images": ["ZmFrZQ=="]}])
    assert dec.action.type == "click" and dec.action.x == 100

    def oa_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"thought":"done","status":"Done","risk_level":"safe","action":{"type":"done","text":"Finished"}}'
                        }
                    }
                ]
            },
        )

    orr = DirectHttpProvider(
        "openrouter", api_key="test-key", transport=httpx.MockTransport(oa_handler)
    )
    dec2 = orr.chat_decision("google/gemini-2.5-flash", [{"role": "user", "content": "hi"}])
    assert dec2.action.type == "done" and dec2.action.text == "Finished"


def test_telemetry_record_and_replay(tmp_path):
    log_path = tmp_path / "runs.jsonl"
    record_step_timing(
        StepTiming(
            ts=1.0,
            step=1,
            provider="gemini-api",
            model="gemini-3.5-flash-lite",
            action="Click at (100, 200)",
            capture_ms=15,
            uia_ms=30,
            inference_ms=420,
            dispatch_ms=20,
            settle_ms=10,
            total_ms=495,
        ),
        path=log_path,
    )
    table = format_replay_table(path=log_path)
    assert "Click at (100, 200)" in table and "420" in table


def test_mcp_server_initialize_list_and_memory(tmp_path):
    srv = StratosMcpServer(
        config=SkydiveConfig(mode="cyco"),
        memory=LongTermMemory(path=tmp_path / "mem.json"),
    )
    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init is not None and init["result"]["serverInfo"]["name"] == "stratos"

    tools = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools is not None
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"stratos_screenshot", "stratos_action", "stratos_speak", "stratos_memory"} <= names

    add_res = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "stratos_memory", "arguments": {"add": "User prefers Edge"}},
        }
    )
    assert add_res is not None and "User prefers Edge" in add_res["result"]["content"][0]["text"]


def test_password_field_masking():
    img = Image.new("RGB", (200, 100), (255, 255, 255))
    masked = mask_image_regions(img, [(100, 200, 300, 200)])
    # Inside masked region (x=40, y=30) should now be black; outside (x=5, y=5) stays white
    assert masked.getpixel((40, 30)) == (0, 0, 0)
    assert masked.getpixel((5, 5)) == (255, 255, 255)


def test_debug_recorder_saves_step_artifacts(tmp_path):
    import base64

    from skydive_ollama.debugger import DebugRecorder

    rec = DebugRecorder(root=tmp_path)
    step_dir = rec.record_step(
        step=1,
        image_b64=base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii"),
        prompt="Click the Send button",
        decision_json='{"status":"Clicking","action":{"type":"click","x":10,"y":20}}',
        meta={"capture_ms": 12.5, "inference_ms": 340.0},
    )
    assert step_dir is not None
    assert (step_dir / "screen.jpg").exists()
    assert "Click the Send button" in (step_dir / "prompt.txt").read_text()
    assert '"click"' in (step_dir / "decision.json").read_text()
    assert "340.0" in (step_dir / "meta.json").read_text()
