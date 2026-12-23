"""Integration tests for OpenAI Codex, Anthropic Claude Code, Google Gemini, and Devin CLIs."""

from __future__ import annotations

import base64
import stat
import sys
import textwrap
from pathlib import Path

from skydive_ollama.coding_cli_client import CodingCliClient, _unwrap_cli_json_envelope
from skydive_ollama.config import CodingCliConfig, SkydiveConfig
from skydive_ollama.providers import create_provider


def _make_exec(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_unwrap_cli_json_envelope() -> None:
    inner = '{"thought":"ok","status":"Done","risk_level":"safe","action":{"type":"done"}}'
    claude_env = f'{{"type":"result","result":{inner!r}}}'
    assert _unwrap_cli_json_envelope('{"type":"result","result":"hello"}') == "hello"
    assert _unwrap_cli_json_envelope('{"response":"from gemini"}') == "from gemini"
    assert _unwrap_cli_json_envelope(inner) == inner
    assert claude_env  # sanity


def test_openai_codex_cli_exec_with_image(tmp_path: Path) -> None:
    codex_bin = _make_exec(
        tmp_path / "codex",
        """
        import json, sys
        from pathlib import Path
        args = sys.argv[1:]
        if "--version" in args:
            print("codex-cli 0.177.4")
            sys.exit(0)
        assert args[0] == "exec"
        assert "--image" in args
        img_path = Path(args[args.index("--image") + 1])
        assert img_path.is_file()
        out_path = Path(args[args.index("-o") + 1])
        prompt = sys.stdin.read()
        assert "Click Export" in prompt
        out_path.write_text(json.dumps({
            "thought": "Saw screen via codex --image",
            "status": "Clicking Export",
            "risk_level": "safe",
            "action": {"type": "click", "x": 810, "y": 120},
        }), encoding="utf-8")
        """,
    )
    fake_img = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")
    cfg = SkydiveConfig(
        provider="openai",
        cli=CodingCliConfig(binary=str(codex_bin), model="gpt-5.4"),
    )
    provider = create_provider(cfg)
    try:
        ok, status = provider.health_check()
        assert ok and "OpenAI Codex CLI" in status
        models = provider.list_models()
        assert any(m.name == "gpt-5.4" for m in models)
        dec = provider.chat_decision(
            "gpt-5.4",
            [
                {"role": "system", "content": "You are STRATOS."},
                {"role": "user", "content": "Click Export", "images": [fake_img]},
            ],
        )
        assert dec.action.type == "click"
        assert dec.action.x == 810
    finally:
        provider.close()


def test_anthropic_claude_code_cli_headless(tmp_path: Path) -> None:
    claude_bin = _make_exec(
        tmp_path / "claude",
        """
        import json, sys
        args = sys.argv[1:]
        if "--version" in args:
            print("2.4.0 (Claude Code)")
            sys.exit(0)
        assert "-p" in args
        assert "--output-format" in args
        prompt = sys.stdin.read()
        assert "latest_screen.jpg" in prompt
        decision = {
            "thought": "Read screenshot via Claude Code",
            "status": "Highlighting chart",
            "risk_level": "safe",
            "action": {"type": "highlight", "x": 500, "y": 400, "width": 200, "height": 120, "shape": "rect"},
        }
        print(json.dumps({"type": "result", "result": json.dumps(decision)}))
        """,
    )
    fake_img = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")
    with CodingCliClient(provider="anthropic", binary=str(claude_bin), default_model="sonnet") as client:
        ok, status = client.health_check()
        assert ok and "Anthropic Claude Code CLI" in status
        dec = client.chat_decision(
            "sonnet",
            [{"role": "user", "content": "Highlight chart", "images": [fake_img]}],
        )
        assert dec.action.type == "highlight"
        assert dec.action.width == 200


def test_gemini_cli_acp_and_headless(tmp_path: Path) -> None:
    gemini_bin = _make_exec(
        tmp_path / "gemini",
        """
        import json, sys
        args = sys.argv[1:]
        if "--version" in args:
            print("gemini-cli 0.24.0")
            sys.exit(0)
        if "--acp" in args:
            for raw in sys.stdin:
                if not raw.strip():
                    continue
                msg = json.loads(raw)
                method = msg.get("method")
                req_id = msg.get("id")
                if method == "initialize":
                    print(json.dumps({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"protocolVersion": 1, "agentCapabilities": {"promptCapabilities": {"image": True}}},
                    }), flush=True)
                elif method == "session/new":
                    print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "gem-1"}}), flush=True)
                elif method == "session/prompt":
                    decision = {
                        "thought": "Pointing via Gemini ACP",
                        "status": "Pointing to Settings",
                        "risk_level": "safe",
                        "action": {"type": "point", "x": 920, "y": 60, "label": "Settings"},
                    }
                    print(json.dumps({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": "gem-1",
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": json.dumps(decision)},
                            },
                        },
                    }), flush=True)
                    print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}}), flush=True)
            sys.exit(0)
        if "-p" in args:
            decision = {
                "thought": "Headless Gemini response",
                "status": "Done",
                "risk_level": "safe",
                "action": {"type": "done", "text": "Finished via Gemini -p"},
            }
            print(json.dumps({"response": json.dumps(decision)}))
            sys.exit(0)
        """,
    )
    fake_img = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")

    # 1. ACP transport (default for Gemini CLI)
    with CodingCliClient(provider="gemini", binary=str(gemini_bin), transport="auto") as client:
        ok, status = client.health_check()
        assert ok and "Google Gemini CLI" in status and "ACP" in status
        dec = client.chat_decision(
            "gemini-2.5-pro",
            [{"role": "user", "content": "Show settings", "images": [fake_img]}],
        )
        assert dec.action.type == "point"
        assert dec.action.label == "Settings"

    # 2. Headless -p transport
    with CodingCliClient(provider="gemini", binary=str(gemini_bin), transport="headless") as client:
        dec2 = client.chat_decision(
            "gemini-2.5-flash",
            [{"role": "user", "content": "Finish", "images": [fake_img]}],
        )
        assert dec2.action.type == "done"
        assert dec2.action.text == "Finished via Gemini -p"
