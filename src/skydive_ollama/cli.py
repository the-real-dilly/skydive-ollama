"""CLI entry point and diagnostics command for Skydive for Ollama."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .capture import ScreenCapturer
from .config import RECOMMENDED_VISION_MODELS, SkydiveConfig
from .ollama_client import OllamaClient, OllamaError
from .voice import voice_dependencies_available


def run_diagnostics(config: SkydiveConfig) -> int:
    """Verify Ollama connectivity, installed vision models, monitors, and local voice setup."""
    print(f"Skydive for Ollama v{__version__}")
    print(f"Config path: {SkydiveConfig.default_config_path()}")
    print(f"Ollama URL:  {config.ollama_url}")
    print(f"Model:       {config.model}")
    print(f"Mode:        {config.mode} | Speed: {config.action_speed}")
    print()

    exit_code = 0
    with OllamaClient(base_url=config.ollama_url, timeout_s=8.0) as client:
        ok, msg = client.health_check()
        print(f"[{'OK' if ok else 'FAIL'}] {msg}")
        if ok:
            try:
                models = client.list_models()
                vision_models = [m for m in models if m.is_vision]
                print(f"[OK] Found {len(models)} model(s) ({len(vision_models)} vision-capable):")
                for m in models:
                    marker = "*" if m.name == config.model else " "
                    print(f"  {marker} {m.display_label}")
                if not vision_models:
                    print("\n[WARN] No vision-capable Ollama models detected. Recommended:")
                    for name, desc in RECOMMENDED_VISION_MODELS[:3]:
                        print(f"  ollama pull {name}   # {desc}")
            except OllamaError as exc:
                print(f"[FAIL] {exc}")
                exit_code = 1
        else:
            exit_code = 1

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
        description="Your own local, private version of OpenAI Skydive powered by Ollama vision models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--url", help="Ollama server URL (default: http://localhost:11434)")
    parser.add_argument("--model", help="Ollama vision model name (e.g. qwen3-vl:8b, qwen2.5vl:7b)")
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
        help="Run Ollama, vision model, monitor, and voice diagnostics without launching the GUI",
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
    if args.url:
        config.ollama_url = args.url
    if args.model:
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
