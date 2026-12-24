"""Persistent user configuration for Skydive Ollama."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ActionSpeed = Literal["deliberate", "balanced", "fast", "turbo"]
AgentMode = Literal["auto", "act", "guide", "cyco", "dry-run"]
UpdateChannel = Literal["releases", "main"]
ProviderType = Literal[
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
]
CliTransport = Literal["auto", "acp", "headless"]
DevinTransport = Literal["acp", "print"]

DEFAULT_BLOCKED_APPS = [
    "1Password",
    "Bitwarden",
    "KeePass",
    "Keychain Access",
    "Passwords",
    "LastPass",
    "Dashlane",
]

RECOMMENDED_VISION_MODELS = [
    ("qwen3-vl:8b", "Best all-around computer-use & OCR (6.2 GB, 8-12 GB VRAM)"),
    ("qwen3-vl:4b", "Fast & lightweight for laptops (3.3 GB, 6-8 GB VRAM)"),
    ("qwen2.5vl:7b", "Proven GUI grounding & bounding boxes (6.0 GB, 8-12 GB VRAM)"),
    ("gemma4:e4b", "Fast multimodal option for 8 GB cards (6.6 GB)"),
    ("qwen3.8:27b", "High-accuracy flagship for 24 GB+ VRAM (18 GB)"),
    ("qwen3-vl:32b", "Maximum Qwen3-VL grounding accuracy (21 GB, 24 GB+ VRAM)"),
]

CLI_PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {
        "label": "OpenAI Codex CLI",
        "binary": "codex",
        "transport": "headless",
        "model_hint": "gpt-5.4 / o3 / default",
        "auth_hint": "Sign in once with `codex login` (or set OPENAI_API_KEY).",
    },
    "devin-fed": {
        "label": "Devin-Fed CLI",
        "binary": "devin-fed",
        "transport": "acp",
        "model_hint": "opus / sonnet / swe-1.6 / default",
        "auth_hint": "Sign in once with `devin-fed auth login`.",
    },
    "devin": {
        "label": "Devin CLI",
        "binary": "devin",
        "transport": "acp",
        "model_hint": "opus / sonnet / swe-1.6 / default",
        "auth_hint": "Sign in once with `devin auth login`.",
    },
    "gemini": {
        "label": "Google Gemini CLI",
        "binary": "gemini",
        "transport": "acp",
        "model_hint": "default / gemini-3.5-flash-lite / gemini-3-pro",
        "auth_hint": "Sign in once with `gemini` (Google Account or GEMINI_API_KEY).",
    },
    "anthropic": {
        "label": "Anthropic Claude Code CLI",
        "binary": "claude",
        "transport": "headless",
        "model_hint": "sonnet / opus / haiku / default",
        "auth_hint": "Sign in once with `claude` (Claude account or ANTHROPIC_API_KEY).",
    },
    "custom-cli": {
        "label": "Custom Coding CLI",
        "binary": "",
        "transport": "acp",
        "model_hint": "optional model flag",
        "auth_hint": "Point to any ACP-compatible or headless coding CLI binary.",
    },
}


class SpeedProfile(BaseModel):
    """Timing parameters controlling how fast STRATOS moves, clicks, and types."""

    move_duration_s: float
    pre_click_pause_s: float
    typing_interval_s: float
    post_action_settle_s: float
    click_interval_s: float = 0.045
    scroll_move_duration_s: float = 0.04
    use_clipboard_paste: bool = False


SPEED_PROFILES: dict[ActionSpeed, SpeedProfile] = {
    "deliberate": SpeedProfile(
        move_duration_s=0.45,
        pre_click_pause_s=0.25,
        typing_interval_s=0.035,
        post_action_settle_s=0.60,
        click_interval_s=0.07,
        scroll_move_duration_s=0.10,
        use_clipboard_paste=False,
    ),
    "balanced": SpeedProfile(
        move_duration_s=0.16,
        pre_click_pause_s=0.06,
        typing_interval_s=0.010,
        post_action_settle_s=0.25,
        click_interval_s=0.045,
        scroll_move_duration_s=0.04,
        use_clipboard_paste=False,
    ),
    "fast": SpeedProfile(
        move_duration_s=0.04,
        pre_click_pause_s=0.015,
        typing_interval_s=0.002,
        post_action_settle_s=0.12,
        click_interval_s=0.03,
        scroll_move_duration_s=0.01,
        use_clipboard_paste=True,
    ),
    "turbo": SpeedProfile(
        move_duration_s=0.0,
        pre_click_pause_s=0.0,
        typing_interval_s=0.0,
        post_action_settle_s=0.06,
        click_interval_s=0.02,
        scroll_move_duration_s=0.0,
        use_clipboard_paste=True,
    ),
}


class VoiceConfig(BaseModel):
    """Local offline speech-to-text settings (powered by faster-whisper)."""

    enabled: bool = True
    start_muted: bool = False
    wake_word_enabled: bool = False
    wake_words: list[str] = Field(default_factory=lambda: ["hey stratos", "ok stratos", "stratos"])
    discord_call_mode: bool = False
    tts_provider: Literal["edge", "elevenlabs", "kokoro", "system"] = "edge"
    tts_output_device: str = ""
    tts_rate: int = Field(default=2, ge=-5, le=5)
    tts_voice: str = "en-US-AvaMultilingualNeural"
    tts_pitch: str = "-3Hz"
    elevenlabs_api_key: str = ""
    preload_model: bool = True
    whisper_model: str = "base.en"
    device: str = "auto"
    compute_type: str = "int8"
    input_device: int | None = None
    input_device_name: str = ""
    sample_rate: int = 16000
    vad_rms_threshold: float = 0.018
    silence_duration_s: float = 0.50
    min_speech_duration_s: float = 0.25
    stop_phrases: list[str] = Field(
        default_factory=lambda: ["stop", "stop stratos", "stop skydive", "cancel", "abort", "halt"]
    )


class AppearanceConfig(BaseModel):
    """Visual styling for the floating panel and transparent screen overlay."""

    panel_bg: str = "#11141c"
    panel_text: str = "#f3f6fb"
    accent_color: str = "#38bdf8"
    overlay_color: str = "#38bdf8"
    panel_opacity: float = Field(default=0.94, ge=0.4, le=1.0)
    show_screen_border_glow: bool = True


class SafetyConfig(BaseModel):
    """Human-in-the-loop and privacy safeguards."""

    confirm_risky_actions: bool = True
    pause_on_human_input: bool = True
    pause_on_mouse_move: bool = False  # moving your mouse no longer interrupts the agent
    mask_password_fields: bool = True  # redact password boxes in screenshots before sending to models
    human_mouse_tolerance_px: int = 48
    double_esc_window_s: float = 1.0
    blocked_apps: list[str] = Field(default_factory=lambda: list(DEFAULT_BLOCKED_APPS))
    risky_text_patterns: list[str] = Field(
        default_factory=lambda: [
            "rm -rf",
            "sudo ",
            "mkfs",
            "dd if=",
            "shutdown",
            "reboot",
            "format ",
            "drop table",
            "delete from",
        ]
    )


class UpdateConfig(BaseModel):
    """Automatic update checking and installation settings."""

    enabled: bool = True
    auto_install: bool = False
    check_on_startup: bool = True
    check_interval_hours: float = Field(default=6.0, ge=0.5, le=168.0)
    channel: UpdateChannel = "releases"
    include_prereleases: bool = False
    repo: str = "the-real-dilly/skydive-ollama"
    manifest_url: str = ""
    skipped_version: str = ""
    last_checked_at: float = 0.0
    installed_commit: str = ""


class DevinFedConfig(BaseModel):
    """Configuration for Devin / Devin-Fed CLI."""

    binary: str = "devin-fed"
    transport: DevinTransport = "acp"
    model: str = ""
    config_path: str = ""
    permission_mode: str = "normal"
    extra_args: list[str] = Field(default_factory=list)

    @staticmethod
    def default_fed_config_path() -> Path:
        """Resolve the standard Federal Devin CLI config location for the current OS."""
        if platform.system() == "Windows":
            base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
            return base / "devin" / "devin-fed" / "config.json"
        xdg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        return xdg / "devin" / "devin-fed" / "config.json"


class CodingCliConfig(BaseModel):
    """Universal settings for OpenAI Codex, Devin, Gemini, Anthropic Claude Code, or custom CLIs."""

    binary: str = ""
    transport: CliTransport = "auto"
    model: str = ""
    config_path: str = ""
    acp_args: list[str] = Field(default_factory=list)
    extra_args: list[str] = Field(default_factory=list)


class HttpApiConfig(BaseModel):
    """Settings for direct HTTP vision APIs (Gemini REST, OpenRouter, OpenAI / LM Studio / vLLM)."""

    base_url: str = ""
    api_key: str = ""
    model: str = ""


class ScheduledTask(BaseModel):
    """A recurring or daily scheduled automation prompt."""

    name: str
    prompt: str
    interval_minutes: int = Field(default=0, ge=0, le=1440)
    daily_time: str = ""  # Optional "HH:MM" (24-hour local time)
    enabled: bool = True


class SkydiveConfig(BaseModel):
    """Top-level configuration for Dilly AI 2.0 — STRATOS."""

    provider: ProviderType = "ollama"
    ollama_url: str = "http://localhost:11434"
    model: str = "qwen3-vl:8b"
    ollama_keep_alive: str = "15m"
    ollama_num_predict: int = Field(default=1024, ge=128, le=4096)
    ollama_num_ctx: int = Field(default=8192, ge=2048, le=65536)
    http_api: HttpApiConfig = Field(default_factory=HttpApiConfig)
    devin: DevinFedConfig = Field(default_factory=DevinFedConfig)
    cli: CodingCliConfig = Field(default_factory=CodingCliConfig)
    request_timeout_s: float = 90.0
    mode: AgentMode = "auto"
    action_speed: ActionSpeed = "balanced"
    monitor_index: int = 1
    locked_window: str = ""  # Optional window title substring to lock capture & clicks to one app
    capture_max_width: int = Field(default=1280, ge=640, le=3840)
    jpeg_quality: int = Field(default=78, ge=40, le=95)
    show_coordinate_grid: bool = True
    max_steps_per_task: int = Field(default=0, ge=0, le=5000)  # 0 = unlimited
    max_actions_per_turn: int = Field(default=5, ge=1, le=10)
    keep_recent_images: int = Field(default=1, ge=1, le=6)
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    temperature: float = Field(default=0.1, ge=0.0, le=1.5)
    debug_mode: bool = False
    custom_instructions: str = ""
    quick_macros: list[dict[str, str]] = Field(
        default_factory=lambda: [
            {"label": "Watch & Reply", "prompt": "Watch this chat screen and reply automatically whenever a new message arrives."},
            {"label": "Video Call", "prompt": "Start a video call and greet them on voice."},
            {"label": "Translate", "prompt": "Translate any foreign-language text visible on my screen into clear English."},
            {"label": "Explain Error", "prompt": "Read any error message on my screen and explain the exact fix step by step."},
            {"label": "Summarize", "prompt": "Summarize what is currently on my screen in 3 concise bullet points."},
        ]
    )
    scheduled_tasks: list[ScheduledTask] = Field(default_factory=list)
    toggle_hotkey: str = "ctrl+space"
    mic_hotkey: str = "cmd+d" if platform.system() == "Darwin" else "ctrl+d"
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    appearance: AppearanceConfig = Field(default_factory=AppearanceConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    updates: UpdateConfig = Field(default_factory=UpdateConfig)

    def active_model_name(self) -> str:
        if self.provider == "ollama":
            return self.model
        if self.provider in ("gemini-api", "openrouter", "openai-api"):
            return self.http_api.model.strip() or self.cli.model.strip()
        if self.provider == "devin-fed":
            return self.devin.model.strip() or self.cli.model.strip()
        return self.cli.model.strip()

    def active_model_label(self) -> str:
        if self.provider == "ollama":
            return self.model
        model = self.active_model_name() or "default"
        display_provider = "devin" if self.provider == "devin-fed" else self.provider
        return f"{display_provider} · {model}"

    def speed_profile(self) -> SpeedProfile:
        return SPEED_PROFILES[self.action_speed]

    @classmethod
    def default_config_path(cls) -> Path:
        if os.environ.get("SKYDIVE_OLLAMA_CONFIG"):
            return Path(os.environ["SKYDIVE_OLLAMA_CONFIG"]).expanduser()
        if platform.system() == "Windows":
            base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
            return base / "skydive-ollama" / "config.json"
        if platform.system() == "Darwin":
            return Path.home() / "Library" / "Application Support" / "skydive-ollama" / "config.json"
        xdg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        return xdg / "skydive-ollama" / "config.json"

    @classmethod
    def load(cls, path: Path | None = None) -> SkydiveConfig:
        target = path or cls.default_config_path()
        if not target.exists():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            return cls.model_validate(raw)
        except Exception:
            return cls()

    def save(self, path: Path | None = None) -> Path:
        target = path or self.default_config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        return target
