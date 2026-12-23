# Dilly AI 2.0 — STRATOS

**Desktop intelligence at the speed of thought.** A local, private, cross-platform real-time computer-use & teaching overlay agent — powered by **Ollama** or **any major Coding CLI (OpenAI Codex, Devin / Devin-Fed, Google Gemini, Anthropic Claude Code, or any ACP CLI)**, plus **offline Whisper voice**.

- **Interactive Demo & Downloads**: https://dillion.dillonmay.com/dilly-ai/stratos/
- **CLI Commands**: `stratos` (alias: `skydive-ollama`)

See your screen continuously, speak or type commands in the same session, steer tasks mid-flight, let STRATOS click & type across any desktop app, or switch to **Guide mode** so it teaches you with glowing on-screen pointers, highlights, and dismissible sticky notes.

---

## Supported Backends (Hot-Swappable in Settings or CLI)

| Provider | CLI Flag | Default Binary & Transport | Auth |
|---|---|---|---|
| **Ollama** | `--provider ollama` | Local/remote HTTP (`localhost:11434`) | Local / none |
| **OpenAI Codex CLI** | `--provider openai` | `codex exec --image ...` (or ACP) | `codex login` |
| **Devin Federal CLI** | `--provider devin-fed` | `devin-fed acp` (or `--print`) | `devin-fed auth login` |
| **Devin CLI** | `--provider devin` | `devin acp` (or `--print`) | `devin auth login` |
| **Google Gemini CLI** | `--provider gemini` | `gemini --acp` (or `gemini -p`) | `gemini` login / `GEMINI_API_KEY` |
| **Anthropic Claude Code** | `--provider anthropic` | `claude -p --output-format json` (or ACP) | `claude` login / `ANTHROPIC_API_KEY` |
| **Custom Coding CLI** | `--provider custom-cli` | Any ACP or headless binary (`--cli-binary`) | Your CLI auth |

## Features

- **Floating Top-Center STRATOS Pill** — Draggable, always-on-top translucent bar (`Ctrl+Space` to show/hide) with an animated status orb, inline prompt bar for typing or steering mid-task, and on-screen replies.
- **Act & Guide (Teach) Modes** —
  - **Auto**: Automatically acts on tasks or draws teaching overlays when you say *"show me where..."*
  - **Act**: Moves the mouse smoothly, clicks, drags, scrolls, types, and presses hotkeys with animated click ripples.
  - **Guide**: Hard-blocks mouse/keyboard mutations and only places on-screen **pointers**, **circle/rectangle highlights**, and **dismissible sticky notes** (each with its own `×` button).
- **Precision Visual Grounding** — Composites an optional invisible **0–1000 normalized coordinate grid** and **last-click crosshair** onto the frame sent to the model so click coordinates stay accurate.
- **Offline Voice + Text in One Session** —
  - Local speech recognition via `faster-whisper` with energy VAD and live audio orb pulse.
  - Toggle mic anytime via the panel button or `Cmd+D` (macOS) / `Ctrl+D` (Windows/Linux).
  - Say **"stop"**, **"stop stratos"**, or **"cancel"** out loud to abort immediately.
- **Safety & Human-First Controls** —
  - **Double-tap `Esc` within 1 second** (or click **Stop**) for an instant emergency stop (also cancels in-flight ACP/headless CLI calls).
  - **Human Input Supersedes Agent**: Move your mouse or start typing and STRATOS pauses automatically so you keep control.
  - **Risky Action Review Gate**: Dual-layer check (model risk flag + deterministic heuristics for destructive shell commands, deletes, sends, payments, quit shortcuts) pauses with an inline **Approve / Deny** banner.
  - **Privacy Shield**: Configurable app blocklist (1Password, Bitwarden, KeePass, Keychain Access, etc.) automatically pauses capture whenever a sensitive app is focused.
- **Customizable** — Action speed (`Deliberate`, `Balanced`, `Fast`), persistent custom instructions, target monitor picker, and custom panel/text/overlay colors.

---

## Quickstart

### One-Click Install

- **macOS / Linux**: Download [`install-mac-linux.sh`](installers/install-mac-linux.sh) (or unzip the release bundle) and run `bash install-mac-linux.sh`.
- **Windows (PowerShell)**: Download [`install-windows.ps1`](installers/install-windows.ps1) (or unzip the release bundle) and run `powershell -ExecutionPolicy Bypass -File install-windows.ps1`.

### Launch with Any Backend

```bash
# Ollama (local GPU / Apple Silicon)
ollama pull qwen3-vl:8b
stratos

# OpenAI Codex CLI
stratos --provider openai --model gpt-5.4

# Devin Federal CLI (ACP stdio by default)
stratos --provider devin-fed --model opus

# Standard Devin CLI
stratos --provider devin

# Google Gemini CLI (native ACP stdio)
stratos --provider gemini --model gemini-2.5-pro

# Anthropic Claude Code CLI
stratos --provider anthropic --model sonnet

# Diagnostics for any backend:
stratos --provider devin-fed --check
```

### Recommended Ollama Vision Models

| Model | Pull Command | Approx. Size | Best For |
|---|---|---|---|
| **Qwen3-VL 8B** *(recommended)* | `ollama pull qwen3-vl:8b` | 6.2 GB | Best all-around GUI grounding & OCR (8–12 GB VRAM) |
| **Qwen3-VL 4B** | `ollama pull qwen3-vl:4b` | 3.3 GB | Fast & lightweight on laptops (6–8 GB VRAM) |
| **Qwen2.5-VL 7B** | `ollama pull qwen2.5vl:7b` | 6.0 GB | Strong GUI bounding-box grounding |
| **Gemma 4 E4B** | `ollama pull gemma4:e4b` | 6.6 GB | Fast multimodal alternative (8 GB VRAM) |
| **Qwen3.8 27B** | `ollama pull qwen3.8:27b` | 18 GB | High-accuracy flagship (24 GB+ VRAM) |
| **Qwen3-VL 32B** | `ollama pull qwen3-vl:32b` | 21 GB | Maximum Qwen3-VL accuracy (24 GB+ VRAM) |

### Manual Install from Source

Requires **Python 3.10+**.

```bash
git clone https://github.com/the-real-dilly/skydive-ollama.git
cd skydive-ollama

# With local offline Whisper voice (recommended):
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[voice]"

# Or text-only (lighter install, no microphone/Whisper dependencies):
pip install -e .
```

### Verify & Launch

```bash
stratos --check
stratos
```

Optional CLI flags:

```bash
stratos --model qwen3-vl:8b --url http://localhost:11434 --mode auto --speed balanced
stratos --provider devin-fed --mode guide --no-voice    # Teach-only overlay via Devin-Fed
```

---

## OS Permissions

### macOS
Grant permissions to your Terminal (or Python launcher) under **System Settings → Privacy & Security**:
1. **Screen Recording** — lets Skydive see your desktop.
2. **Accessibility** — lets Skydive click, scroll, type, and listen for global hotkeys (`Ctrl+Space`, double-`Esc`).
3. **Microphone** *(optional)* — for local Whisper voice input.

### Windows
Works out of the box. If controlling elevated (Administrator) windows, launch your terminal as Administrator.

### Linux
- Works best on **X11** (full screen capture, mouse/keyboard control, active-window detection via `xdotool`, and global hotkeys).
- Install `xdotool` (`sudo apt install xdotool`) for active-window privacy detection, and `libportaudio2` (`sudo apt install libportaudio2`) for `sounddevice` microphone capture.
- On Wayland, window capture and global synthetic input are restricted by the compositor; use an X11 session or XWayland for full control.

---

## Shortcuts & Controls

| Action | Shortcut / Trigger |
|---|---|
| Show / hide Skydive panel | `Ctrl+Space` |
| Mute / unmute microphone | `Cmd+D` (macOS) / `Ctrl+D` (Windows & Linux) |
| Emergency stop | Double-tap `Esc` within 1 second, click **Stop**, or say **"stop"** |
| Take over immediately | Move your mouse or start typing |
| Clear on-screen marks | Click **Clear**, type `clear`, or click `×` on any sticky note |

---

## Architecture

```text
src/skydive_ollama/
├── config.py           # Persistent JSON config, speed profiles, safety & appearance settings
├── models.py           # Pydantic action/overlay schemas, 0-1000 coordinate mapping, resilient parser
├── prompts.py          # Mode-aware system prompts (Auto / Act / Guide) + custom instructions
├── ollama_client.py    # Ollama /api/tags, /api/show, and /api/chat client with schema fallback
├── capture.py          # mss screen capture, active-window privacy filter, 0-1000 grid & frame diffing
├── safety.py           # Dual-layer risk classifier, double-Esc detector, human takeover tracker
├── executor.py         # Cross-platform PyAutoGUI executor with speed profiles & cursor previews
├── agent.py            # Real-time threaded vision-action loop with mid-task steering & approval gate
├── voice.py            # Offline faster-whisper + sounddevice VAD listener & stop-phrase detector
├── app.py              # Main PySide6 application controller & system tray integration
├── cli.py              # CLI entry point & --check diagnostics
└── ui/
    ├── panel.py        # Floating top-center pill, animated orb, inline prompt, approval banner
    ├── overlay.py      # Full-screen click-through canvas (pointers, highlights, ripples, sticky notes)
    └── settings_dialog.py  # Tabbed settings modal
```

---

## Development & Tests

```bash
pip install -e ".[dev]"
QT_QPA_PLATFORM=offscreen pytest
ruff check src tests
```

## License

MIT
