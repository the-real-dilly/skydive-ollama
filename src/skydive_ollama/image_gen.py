"""Generate images (Gemini / OpenAI / Pollinations) and copy them to the OS clipboard for sending."""

from __future__ import annotations

import base64
import io
import logging
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

import httpx
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def default_generated_dir() -> Path:
    base = Path.home() / ".dilly-ai" / "stratos" / "generated"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:36] or "image"


def _save_png_bytes(raw: bytes, out_path: Path) -> Path:
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def _try_gemini_api(prompt: str, timeout_s: float) -> bytes | None:
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        return None
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash-image:generateContent?key={api_key}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }
    try:
        resp = httpx.post(url, json=body, timeout=timeout_s)
        if resp.status_code != 200:
            logger.debug("Gemini image API returned %d: %s", resp.status_code, resp.text[:200])
            return None
        for cand in resp.json().get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    return base64.b64decode(inline["data"])
    except Exception as exc:
        logger.debug("Gemini image generation failed: %s", exc)
    return None


def _try_openai_api(prompt: str, timeout_s: float) -> bytes | None:
    api_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        return None
    try:
        resp = httpx.post(
            "https://api.openai.com/v1/images/generations",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": "gpt-image-1", "prompt": prompt, "size": "1024x1024"},
            timeout=timeout_s,
        )
        if resp.status_code != 200:
            logger.debug("OpenAI image API returned %d: %s", resp.status_code, resp.text[:200])
            return None
        data = resp.json().get("data", [])
        if data:
            if data[0].get("b64_json"):
                return base64.b64decode(data[0]["b64_json"])
            if data[0].get("url"):
                img_resp = httpx.get(data[0]["url"], timeout=timeout_s)
                img_resp.raise_for_status()
                return img_resp.content
    except Exception as exc:
        logger.debug("OpenAI image generation failed: %s", exc)
    return None


def _try_pollinations(prompt: str, width: int, height: int, timeout_s: float) -> bytes | None:
    """Free zero-key image generation fallback via Pollinations.ai."""
    encoded = quote(prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={width}&height={height}&nologo=true&seed={int(time.time()) % 100000}"
    )
    try:
        resp = httpx.get(url, follow_redirects=True, timeout=timeout_s)
        if resp.status_code == 200 and resp.content and len(resp.content) > 1000:
            return resp.content
        logger.debug("Pollinations returned status %d", resp.status_code)
    except Exception as exc:
        logger.debug("Pollinations image generation failed: %s", exc)
    return None


def _fallback_poster(prompt: str, width: int = 768, height: int = 512) -> bytes:
    """Offline fallback card so image generation never crashes without network/keys."""
    img = Image.new("RGB", (width, height), (11, 18, 32))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (24, 24, width - 24, height - 24), radius=24, outline=(56, 189, 248), width=4
    )
    draw.text((48, 56), "STRATOS", fill=(56, 189, 248))
    # Wrap prompt text simply across lines
    words = prompt.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 > 52:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    y = 120
    for line in lines[:12]:
        draw.text((48, y), line, fill=(226, 232, 240))
        y += 28
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_image_file(
    prompt: str,
    output_dir: Path | None = None,
    width: int = 1024,
    height: int = 1024,
    timeout_s: float = 45.0,
) -> tuple[Path, str]:
    """Generate an image for `prompt`, save as PNG, and return (path, provider_used)."""
    cleaned = prompt.strip()
    if not cleaned:
        raise ValueError("Image prompt cannot be empty.")

    out_dir = output_dir or default_generated_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{int(time.time())}_{_slugify(cleaned)}.png"

    for name, fn in (
        ("gemini", lambda: _try_gemini_api(cleaned, timeout_s)),
        ("openai", lambda: _try_openai_api(cleaned, timeout_s)),
        ("pollinations", lambda: _try_pollinations(cleaned, width, height, timeout_s)),
    ):
        raw = fn()
        if raw:
            try:
                return _save_png_bytes(raw, out_path), name
            except Exception as exc:
                logger.debug("Failed to decode image bytes from %s: %s", name, exc)

    return _save_png_bytes(_fallback_poster(cleaned), out_path), "offline-card"


def copy_image_to_clipboard(image_path: Path) -> bool:
    """Copy a PNG image to the system clipboard so Ctrl+V / Cmd+V pastes it into Discord/chat."""
    path_str = str(image_path.resolve())
    sys_name = platform.system()

    try:
        if sys_name == "Windows":
            env = dict(os.environ)
            env["STRATOS_IMG_PATH"] = path_str
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "Add-Type -AssemblyName System.Drawing; "
                "$img = [System.Drawing.Image]::FromFile($env:STRATOS_IMG_PATH); "
                "[System.Windows.Forms.Clipboard]::SetImage($img); "
                "$img.Dispose()"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-STA", "-Command", ps],
                env=env,
                check=True,
                timeout=10.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return True

        if sys_name == "Darwin":
            escaped = path_str.replace('"', '\\"')
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'set the clipboard to (read (POSIX file "{escaped}") as «class PNGf»)',
                ],
                check=True,
                timeout=10.0,
            )
            return True

        # Linux: wl-copy (Wayland) or xclip (X11)
        if shutil.which("wl-copy"):
            with open(path_str, "rb") as f:
                subprocess.run(["wl-copy", "--type", "image/png"], stdin=f, check=True, timeout=10.0)
            return True
        if shutil.which("xclip"):
            subprocess.run(
                ["xclip", "-selection", "clipboard", "-t", "image/png", "-i", path_str],
                check=True,
                timeout=10.0,
            )
            return True
    except Exception as exc:
        logger.warning("Failed to copy image to clipboard: %s", exc)
    return False
