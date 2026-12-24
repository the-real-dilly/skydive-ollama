"""CLI entry point and diagnostics command for Dilly AI 2.0 — STRATOS."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __app_name__, __version__
from .capture import ScreenCapturer
from .config import CLI_PROVIDER_DEFAULTS, RECOMMENDED_VISION_MODELS, DevinFedConfig, SkydiveConfig
from .providers import ProviderError, create_provider
from .voice import voice_dependencies_available

PROVIDER_CHOICES = (
    "ollama",
    "gemini-api",
    "openrouter",
    "openai-api",
    "openai",
    "devin-fed",
    "devin",
    "gemini",
    "anthropic",
    "custom-cli",
)


def run_diagnostics(config: SkydiveConfig) -> int:
    """Verify active provider connectivity, available models, monitors, and local voice setup."""
    print(f"{__app_name__} v{__version__}")
    print(f"Config path: {SkydiveConfig.default_config_path()}")
    print(f"Provider:    {config.provider}")
    if config.provider == "ollama":
        print(f"Ollama URL:  {config.ollama_url}")
        print(f"Model:       {config.model}")
    elif config.provider == "devin-fed":
        print(f"Devin CLI:   {config.devin.binary} (transport: {config.devin.transport})")
        print(f"Devin cfg:   {config.devin.config_path or DevinFedConfig.default_fed_config_path()}")
        print(f"Model:       {config.devin.model or '(devin-fed default)'}")
    else:
        default_bin = CLI_PROVIDER_DEFAULTS.get(config.provider, {}).get("binary", "")
        print(f"CLI binary:  {config.cli.binary or default_bin} (transport: {config.cli.transport})")
        print(f"Model:       {config.cli.model or '(CLI default)'}")
    print(f"Mode:        {config.mode} | Speed: {config.action_speed}")
    print()

    exit_code = 0
    provider = create_provider(config)
    try:
        ok, msg = provider.health_check()
        print(f"[{'OK' if ok else 'FAIL'}] {msg}")
        if ok:
            try:
                models = provider.list_models()
                active_model = config.active_model_name()
                if config.provider == "ollama":
                    vision_models = [m for m in models if getattr(m, "is_vision", False)]
                    print(f"[OK] Found {len(models)} model(s) ({len(vision_models)} vision-capable):")
                else:
                    print(f"[OK] Available {config.provider} model(s) ({len(models)}):")
                for m in models:
                    marker = "*" if m.name == active_model else " "
                    print(f"  {marker} {m.display_label}")
                if config.provider == "ollama" and not any(getattr(m, "is_vision", False) for m in models):
                    print("\n[WARN] No vision-capable Ollama models detected. Recommended:")
                    for name, desc in RECOMMENDED_VISION_MODELS[:3]:
                        print(f"  ollama pull {name}   # {desc}")
            except ProviderError as exc:
                print(f"[FAIL] {exc}")
                exit_code = 1
        else:
            exit_code = 1
    finally:
        provider.close()

    try:
        monitors = ScreenCapturer().list_monitors()
        print(f"\n[OK] Detected {len(monitors)} display(s):")
        for m in monitors:
            print(f"  Display {m.index}: {m.width}x{m.height} at ({m.left}, {m.top})")
    except Exception as exc:
        print(f"\n[WARN] Monitor detection unavailable in this environment: {exc}")

    voice_ok, voice_msg = voice_dependencies_available()
    print(f"\n[{'OK' if voice_ok else 'INFO'}] {voice_msg}")
    return exit_code


def run_update(config: SkydiveConfig, install: bool) -> int:
    """Check for (and optionally install) a STRATOS update."""
    import time

    from .updater import AutoUpdater, UpdateError

    with AutoUpdater(config.updates, __version__) as updater:
        try:
            info = updater.check_for_updates(force=True)
        except UpdateError as exc:
            print(f"Update check failed: {exc}")
            return 1
        config.updates.last_checked_at = time.time()
        print(info.summary_line)
        if not (install and info.available):
            config.save()
            return 0
        result = updater.install_update(info, on_progress=print)
        print(result.message)
        if result.success and info.commit_sha and info.tag_name == "main":
            config.updates.installed_commit = info.commit_sha
        config.save()
        return 0 if result.success else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratos",
        description=(
            "Dilly AI 2.0 — STRATOS: real-time desktop computer-use & teaching overlay agent "
            "supporting Ollama, OpenAI Codex CLI, Devin / Devin-Fed CLI, Gemini CLI, and Anthropic Claude Code."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        help="Backend provider: ollama, openai (codex), devin-fed, devin, gemini, anthropic (claude), or custom-cli",
    )
    parser.add_argument("--url", help="Ollama server URL (default: http://localhost:11434)")
    parser.add_argument(
        "--model",
        help="Model name (e.g. qwen3-vl:8b, gpt-5.4, opus, gemini-2.5-pro, sonnet)",
    )
    parser.add_argument(
        "--cli-binary",
        "--devin-binary",
        dest="cli_binary",
        help="Override coding CLI binary name or path (e.g. codex, devin-fed, gemini, claude)",
    )
    parser.add_argument(
        "--cli-transport",
        "--devin-transport",
        dest="cli_transport",
        choices=("auto", "acp", "print", "headless"),
        help="Coding CLI transport: auto (default), acp (JSON-RPC stdio), or headless/--print",
    )
    parser.add_argument(
        "--cli-config",
        "--devin-config",
        dest="cli_config",
        help="Optional explicit CLI config.json path",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "act", "guide", "cyco", "dry-run"),
        help="Interaction mode: auto, act, guide, dry-run (preview only), or cyco (auto-accept everything)",
    )
    parser.add_argument(
        "--speed",
        choices=("deliberate", "balanced", "fast", "turbo"),
        help="Cursor and typing speed profile",
    )
    parser.add_argument("--api-key", help="API key for direct HTTP providers (gemini-api, openrouter, openai-api)")
    parser.add_argument("--api-url", help="Custom base URL for openai-api / LM Studio / vLLM / OpenRouter")
    parser.add_argument("--no-voice", action="store_true", help="Disable local Whisper voice input")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run provider, model, monitor, and voice diagnostics without launching the GUI",
    )
    parser.add_argument("--bench", action="store_true", help="Benchmark capture, UIA, and provider latency")
    parser.add_argument("--replay", action="store_true", help="Print per-step timing table from recent runs")
    parser.add_argument("--mcp", action="store_true", help="Run STRATOS as a local stdio MCP server for other agents")
    parser.add_argument("--live-voice", action="store_true", help="Run full-duplex Gemini Live voice + screen session")
    parser.add_argument("--update", action="store_true", help="Check for and install the latest STRATOS")
    parser.add_argument("--check-update", action="store_true", help="Only check whether an update exists")
    parser.add_argument("--channel", choices=("releases", "main"), help="Update channel")
    parser.add_argument("--install-app", action="store_true", help="Install desktop launcher / menu entry")
    parser.add_argument("--uninstall-app", action="store_true", help="Remove desktop launcher")
    parser.add_argument(
        "--window",
        help="Lock STRATOS capture and clicks to a single window title substring (e.g. 'Discord' or 'Edge')",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Advanced Debug Mode (verbose logs + per-step screenshots/prompts/JSON snapshots)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if (args.verbose or args.debug) else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = SkydiveConfig.load()
    if args.debug:
        config.debug_mode = True
    if args.window is not None:
        config.locked_window = args.window.strip()
    if args.provider:
        config.provider = args.provider
    if args.url:
        config.ollama_url = args.url
    if args.api_key:
        config.http_api.api_key = args.api_key
    if args.api_url:
        config.http_api.base_url = args.api_url

    if args.cli_binary:
        if config.provider == "devin-fed":
            config.devin.binary = args.cli_binary
        else:
            config.cli.binary = args.cli_binary

    if args.cli_transport:
        if config.provider == "devin-fed":
            config.devin.transport = "print" if args.cli_transport in ("print", "headless") else "acp"
        else:
            config.cli.transport = (
                "headless" if args.cli_transport == "print" else args.cli_transport
            )

    if args.cli_config:
        if config.provider == "devin-fed":
            config.devin.config_path = args.cli_config
        else:
            config.cli.config_path = args.cli_config

    if args.model:
        if config.provider == "ollama":
            config.model = args.model
        elif config.provider in ("gemini-api", "openrouter", "openai-api"):
            config.http_api.model = args.model
        elif config.provider == "devin-fed":
            config.devin.model = args.model
        else:
            config.cli.model = args.model

    if args.mode:
        config.mode = args.mode
    if args.speed:
        config.action_speed = args.speed
    if args.no_voice:
        config.voice.enabled = False

    if args.channel:
        config.updates.channel = args.channel

    if args.install_app:
        from .desktop_app import install_desktop_app

        for path in install_desktop_app():
            print(f"Installed: {path}")
        return 0
    if args.uninstall_app:
        from .desktop_app import uninstall_desktop_app

        for path in uninstall_desktop_app():
            print(f"Removed: {path}")
        return 0
    if args.update or args.check_update:
        return run_update(config, install=args.update)
    if args.bench:
        from .telemetry import run_benchmark

        print(run_benchmark(config))
        return 0
    if args.replay:
        from .telemetry import format_replay_table

        print(format_replay_table())
        return 0
    if args.mcp:
        from .mcp_server import StratosMcpServer

        return StratosMcpServer(config=config).serve_stdio()
    if args.live_voice:
        from .live_voice import LiveVoiceSession

        return LiveVoiceSession(config=config).run()

    if args.check:
        return run_diagnostics(config)

    from .app import run_desktop_app

    return run_desktop_app(config)


if __name__ == "__main__":
    sys.exit(main())
