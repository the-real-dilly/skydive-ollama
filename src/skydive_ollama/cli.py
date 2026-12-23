"""CLI entry point and diagnostics command for Skydive (Ollama & Devin-Fed CLI)."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .capture import ScreenCapturer
from .config import RECOMMENDED_VISION_MODELS, DevinFedConfig, SkydiveConfig
from .providers import ProviderError, create_provider
from .voice import voice_dependencies_available


def run_diagnostics(config: SkydiveConfig) -> int:
    """Verify active provider connectivity, available models, monitors, and local voice setup."""
    print(f"Skydive v{__version__}")
    print(f"Config path: {SkydiveConfig.default_config_path()}")
    print(f"Provider:    {config.provider}")
    if config.provider == "devin-fed":
        print(f"Devin CLI:   {config.devin.binary} (transport: {config.devin.transport})")
        print(
            f"Devin cfg:   {config.devin.config_path or DevinFedConfig.default_fed_config_path()}"
        )
        print(f"Model:       {config.devin.model or '(devin-fed default)'}")
    else:
        print(f"Ollama URL:  {config.ollama_url}")
        print(f"Model:       {config.model}")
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
                active_model = config.devin.model if config.provider == "devin-fed" else config.model
                if config.provider == "ollama":
                    vision_models = [m for m in models if getattr(m, "is_vision", False)]
                    print(f"[OK] Found {len(models)} model(s) ({len(vision_models)} vision-capable):")
                else:
                    print(f"[OK] Found {len(models)} Devin-Fed model(s):")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skydive-ollama",
        description="Your own local version of OpenAI Skydive powered by Ollama or Devin-Fed CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--provider",
        choices=("ollama", "devin-fed"),
        help="Backend provider: ollama (default) or devin-fed (Federal Devin CLI)",
    )
    parser.add_argument("--url", help="Ollama server URL (default: http://localhost:11434)")
    parser.add_argument(
        "--model",
        help="Model name (e.g. qwen3-vl:8b for Ollama, or opus / sonnet / swe-1.6 for devin-fed)",
    )
    parser.add_argument(
        "--devin-binary",
        help="Devin-Fed CLI binary name or path (default: devin-fed)",
    )
    parser.add_argument(
        "--devin-transport",
        choices=("acp", "print"),
        help="Devin-Fed CLI transport: acp (persistent JSON-RPC stdio, default) or print (--print)",
    )
    parser.add_argument(
        "--devin-config",
        help="Optional explicit Devin-Fed config.json path",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "act", "guide"),
        help="Interaction mode: auto, act (click/type), or guide (teach-only overlay)",
    )
    parser.add_argument(
        "--speed",
        choices=("deliberate", "balanced", "fast"),
        help="Cursor and typing speed profile",
    )
    parser.add_argument("--no-voice", action="store_true", help="Disable local Whisper voice input")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run provider, model, monitor, and voice diagnostics without launching the GUI",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = SkydiveConfig.load()
    if args.provider:
        config.provider = args.provider
    if args.url:
        config.ollama_url = args.url
    if args.devin_binary:
        config.devin.binary = args.devin_binary
    if args.devin_transport:
        config.devin.transport = args.devin_transport
    if args.devin_config:
        config.devin.config_path = args.devin_config
    if args.model:
        if config.provider == "devin-fed":
            config.devin.model = args.model
        else:
            config.model = args.model
    if args.mode:
        config.mode = args.mode
    if args.speed:
        config.action_speed = args.speed
    if args.no_voice:
        config.voice.enabled = False

    if args.check:
        return run_diagnostics(config)

    from .app import run_desktop_app

    return run_desktop_app(config)


if __name__ == "__main__":
    sys.exit(main())
