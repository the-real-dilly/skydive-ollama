# Skydive for Ollama (+ Devin-Fed CLI)

Your own **local, private, cross-platform version of OpenAI Skydive** — powered by **Ollama vision models** or the **Devin Federal CLI (`devin-fed`)**, plus **offline Whisper voice**.

See your screen continuously, speak or type commands in the same session, steer tasks mid-flight, let it click & type across any desktop app, or switch to **Guide mode** so it teaches you with glowing on-screen pointers, highlights, and dismissible sticky notes.

---

## Features

- **Dual Model Backends (Hot-Swappable in Settings or CLI)** —
  - **Ollama**: Connects to local or remote Ollama (`http://localhost:11434` or `--url http://gpu-box:11434`), auto-discovers vision models, and uses structured JSON schema output (`format`).
  - **Devin-Fed CLI (`devin-fed`)**: Connects directly to your authenticated Federal Devin CLI via **ACP (`devin-fed acp`)** over stdio JSON-RPC (fast persistent session with native base64 image blocks) or non-interactive **`--print`** mode. Automatically detects `devin-fed` login (`devin-fed auth status`), Federal config path (`%APPDATA%\devin\devin-fed\config.json` / `~/.config/devin/devin-fed/config.json`), and provisioned models (`devin-fed models list --format json`).
- **Floating Top-Center Skydive Pill** — Draggable, always-on-top translucent bar (`Ctrl+Space` to show/hide) with an animated status orb, inline prompt bar for typing or steering mid-task, and on-screen replies.
- **Act & Guide (Teach) Modes** —
  - **Auto**: Automatically acts on tasks or draws teaching overlays when you say *"show me where..."*
  - **Act**: Moves the mouse smoothly, clicks, drags, scrolls, types, and presses hotkeys with animated click ripples.
  - **Guide**: Hard-blocks mouse/keyboard mutations and only places on-screen **pointers**, **circle/rectangle highlights**, and **dismissible sticky notes** (each with its own `×` button).
- **Precision Visual Grounding** — Composites an optional invisible **0–1000 normalized coordinate grid** and **last-click crosshair** onto the frame sent to the model so click coordinates stay accurate.
- **Offline Voice + Text in One Session** —
  - Local speech recognition via `faster-whisper` with energy VAD and live audio orb pulse.
  - Toggle mic anytime via the panel button or `Cmd+D` (macOS) / `Ctrl+D` (Windows/Linux).
  - Say **"stop"** or **"cancel"** out loud to abort immediately.
- **Safety & Human-First Controls** —
  - **Double-tap `Esc` within 1 second** (or click **Stop**) for an instant emergency stop (also cancels in-flight `devin-fed` ACP/`--print` calls).
  - **Human Input Supersedes Agent**: Move your mouse or start typing and Skydive pauses automatically so you keep control.
  - **Risky Action Review Gate**: Dual-layer check (model risk flag + deterministic heuristics for destructive shell commands, deletes, sends, payments, quit shortcuts) pauses with an inline **Approve / Deny** banner.
  - **Privacy Shield**: Configurable app blocklist (1Password, Bitwarden, KeePass, Keychain Access, etc.) automatically pauses capture whenever a sensitive app is focused.
- **Customizable** — Action speed (`Deliberate`, `Balanced`, `Fast`), persistent custom instructions, target monitor picker, and custom panel/text/overlay colors.

---

## Quickstart

### Option A: Connect to Ollama

Install Ollama from [ollama.com](https://ollama.com), then pull a vision model that fits your GPU / Apple Silicon memory:

| Model | Pull Command | Approx. Size | Best For |
|---|---|---|---|
| **Qwen3-VL 8B** *(recommended)* | `ollama pull qwen3-vl:8b` | 6.2 GB | Best all-around GUI grounding & OCR (8–12 GB VRAM) |
| **Qwen3-VL 4B** | `ollama pull qwen3-vl:4b` | 3.3 GB | Fast & lightweight on laptops (6–8 GB VRAM) |
| **Qwen2.5-VL 7B** | `ollama pull qwen2.5vl:7b` | 6.0 GB | Strong GUI bounding-box grounding |
| **Gemma 4 E4B** | `ollama pull gemma4:e4b` | 6.6 GB | Fast multimodal alternative (8 GB VRAM) |
| **Qwen3.8 27B** | `ollama pull qwen3.8:27b` | 18 GB | High-accuracy flagship (24 GB+ VRAM) |
| **Qwen3-VL 32B** | `ollama pull qwen3-vl:32b` | 21 GB | Maximum Qwen3-VL accuracy (24 GB+ VRAM) |

### Option B: Connect to Devin-Fed CLI (`devin-fed`)

Make sure `devin-fed` is installed and signed in:

```bash
devin-fed auth status          # If not logged in, run: devin-fed auth login
devin-fed models list          # See models provisioned for your Federal org
```

Then run Skydive with `--provider devin-fed` (or switch to **Devin-Fed CLI** anytime inside the Settings dialog):

```bash
# Verify devin-fed binary, login, and models:
skydive-ollama --provider devin-fed --check

# Launch using fast persistent ACP over stdio (default):
skydive-ollama --provider devin-fed

# Optionally pick a specific model, custom binary path, or --print transport:
skydive-ollama --provider devin-fed --model opus --devin-transport acp
skydive-ollama --provider devin-fed --devin-binary /path/to/devin-fed --devin-transport print
```

### Install `skydive-ollama`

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
skydive-ollama --check
skydive-ollama
```

Optional CLI flags:

```bash
skydive-ollama --model qwen3-vl:8b --url http://localhost:11434 --mode auto --speed balanced
skydive-ollama --provider devin-fed --mode guide --no-voice    # Teach-only overlay via Devin-Fed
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
