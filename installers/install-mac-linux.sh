#!/usr/bin/env bash
set -euo pipefail

# Dilly AI 2.0 — STRATOS one-click installer for macOS & Linux
APP_DIR="${STRATOS_HOME:-$HOME/.dilly-ai/stratos}"
REPO_URL="https://github.com/the-real-dilly/skydive-ollama.git"
WHEEL_URL="https://dillion.dillonmay.com/dilly-ai/downloads/skydive_ollama-0.4.1-py3-none-any.whl"
WITH_VOICE="${STRATOS_VOICE:-1}"

echo "=================================================="
echo "  DILLY AI 2.0 — STRATOS (v0.4.1) Installer"
echo "  Desktop Computer-Use & Teaching Overlay Agent"
echo "=================================================="

PYTHON_BIN="$(command -v python3 || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: Python 3.10+ is required. Install Python 3 from https://python.org and re-run."
  exit 1
fi

mkdir -p "$APP_DIR"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/3] Creating virtual environment in $APP_DIR/.venv ..."
"$PYTHON_BIN" -m venv "$APP_DIR/.venv"
PIP="$APP_DIR/.venv/bin/pip"
"$PIP" install --upgrade pip >/dev/null

echo "[2/3] Installing Dilly AI 2.0 — STRATOS ..."
LOCAL_WHEEL="$(find "$SCRIPT_DIR" -maxdepth 2 -name 'skydive_ollama-*.whl' 2>/dev/null | head -n 1 || true)"
if [[ -n "$LOCAL_WHEEL" ]]; then
  if [[ "$WITH_VOICE" == "1" ]]; then
    "$PIP" install "${LOCAL_WHEEL}[voice]" || "$PIP" install "$LOCAL_WHEEL"
  else
    "$PIP" install "$LOCAL_WHEEL"
  fi
elif [[ -f "$SCRIPT_DIR/pyproject.toml" ]]; then
  if [[ "$WITH_VOICE" == "1" ]]; then
    "$PIP" install "$SCRIPT_DIR[voice]" || "$PIP" install "$SCRIPT_DIR"
  else
    "$PIP" install "$SCRIPT_DIR"
  fi
else
  if [[ "$WITH_VOICE" == "1" ]]; then
    "$PIP" install "${WHEEL_URL}" faster-whisper sounddevice || "$PIP" install "${WHEEL_URL}"
  else
    "$PIP" install "${WHEEL_URL}"
  fi
fi

mkdir -p "$HOME/.local/bin"
ln -sf "$APP_DIR/.venv/bin/stratos" "$HOME/.local/bin/stratos"

echo "[3/3] Verifying installation ..."
"$APP_DIR/.venv/bin/stratos" --version

echo ""
echo "Installed Dilly AI 2.0 — STRATOS!"
echo ""
echo "Run with Ollama (default):"
echo "  ollama pull qwen3-vl:8b"
echo "  $APP_DIR/.venv/bin/stratos"
echo ""
echo "Run with a coding CLI (OpenAI, Devin, Gemini, or Anthropic):"
echo "  $APP_DIR/.venv/bin/stratos --provider devin"
echo ""
echo "Tip: add \$HOME/.local/bin to your PATH to run 'stratos' from anywhere."
