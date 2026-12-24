"""Fast cross-platform screen capture, privacy checks, coordinate grid, and frame diffing."""

from __future__ import annotations

import base64
import io
import logging
import platform
import subprocess
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import MonitorBounds

logger = logging.getLogger(__name__)


@dataclass
class CapturedFrame:
    """A captured screen frame plus metadata and encoded payload for Ollama."""

    image: Image.Image
    annotated_image: Image.Image
    base64_jpeg: str
    monitor: MonitorBounds
    active_window: str
    thumbnail: np.ndarray


class ScreenCaptureBackend(Protocol):
    """Protocol for screen capture backends (enables deterministic testing)."""

    def list_monitors(self) -> list[MonitorBounds]: ...
    def grab_monitor(self, monitor_index: int) -> tuple[Image.Image, MonitorBounds]: ...


def get_active_window_title() -> str:
    """Best-effort detection of the focused window/application name across macOS, Windows, and Linux."""
    system = platform.system()
    try:
        if system == "Darwin":
            script = (
                'tell application "System Events"\n'
                'set frontApp to name of first application process whose frontmost is true\n'
                'return frontApp\n'
                'end tell'
            )
            out = subprocess.check_output(
                ["osascript", "-e", script],
                stderr=subprocess.DEVNULL,
                timeout=0.5,
                text=True,
            ).strip()
            return out
        if system == "Windows":
            import ctypes

            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            hwnd = user32.GetForegroundWindow()
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                return buf.value
            return ""
        if system == "Linux":
            out = subprocess.check_output(
                ["xdotool", "getactivewindow", "getwindowname"],
                stderr=subprocess.DEVNULL,
                timeout=0.4,
                text=True,
            ).strip()
            return out
    except Exception:
        return ""
    return ""


def match_blocked_app(active_window: str, blocked_apps: list[str]) -> str | None:
    """Return the matched blocked app pattern if the active window is sensitive."""
    if not active_window:
        return None
    lowered = active_window.lower()
    for app in blocked_apps:
        token = app.strip()
        if token and token.lower() in lowered:
            return token
    return None


_GRID_CACHE: dict[tuple[int, int], Image.Image] = {}


def _grid_overlay(width: int, height: int) -> Image.Image:
    """Build (and cache per-resolution) the static 0-1000 grid layer."""
    key = (width, height)
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    line_color = (56, 189, 248, 72)
    label_bg = (15, 23, 42, 175)
    label_fg = (224, 242, 254, 235)
    for step in range(100, 1000, 100):
        x = int(round((step / 1000.0) * width))
        y = int(round((step / 1000.0) * height))
        draw.line([(x, 0), (x, height)], fill=line_color, width=1)
        draw.line([(0, y), (width, y)], fill=line_color, width=1)
        draw.rectangle([(x - 14, 2), (x + 16, 16)], fill=label_bg)
        draw.text((x - 11, 3), str(step), fill=label_fg, font=font)
        draw.rectangle([(2, y - 7), (30, y + 7)], fill=label_bg)
        draw.text((4, y - 6), str(step), fill=label_fg, font=font)
    if len(_GRID_CACHE) > 4:
        _GRID_CACHE.clear()
    _GRID_CACHE[key] = overlay
    return overlay


def draw_coordinate_grid(
    image: Image.Image,
    last_click: tuple[int, int] | None = None,
) -> Image.Image:
    """Overlay a crisp, subtle 0-1000 coordinate grid and optional last-click crosshair.

    Drawn only onto the image copy sent to Ollama so local VLMs can localize buttons accurately.
    """
    annotated = image.convert("RGBA")
    width, height = annotated.size
    combined = Image.alpha_composite(annotated, _grid_overlay(width, height))
    draw = ImageDraw.Draw(combined)

    if last_click is not None:
        lx = int(round((max(0, min(1000, last_click[0])) / 1000.0) * width))
        ly = int(round((max(0, min(1000, last_click[1])) / 1000.0) * height))
        r = 12
        cross_color = (244, 63, 94, 220)
        draw.ellipse([(lx - r, ly - r), (lx + r, ly + r)], outline=cross_color, width=2)
        draw.line([(lx - r - 5, ly), (lx + r + 5, ly)], fill=cross_color, width=2)
        draw.line([(lx, ly - r - 5), (lx, ly + r + 5)], fill=cross_color, width=2)

    return combined.convert("RGB")


def compute_thumbnail(image: Image.Image, size: tuple[int, int] = (96, 54)) -> np.ndarray:
    """Compute a small grayscale thumbnail array for fast frame-change detection."""
    small = image.convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32) / 255.0


def frame_difference(thumb_a: np.ndarray | None, thumb_b: np.ndarray | None) -> float:
    """Mean absolute difference in [0.0, 1.0] between two screen thumbnails."""
    if thumb_a is None or thumb_b is None or thumb_a.shape != thumb_b.shape:
        return 1.0
    return float(np.mean(np.abs(thumb_a - thumb_b)))


def encode_jpeg_base64(image: Image.Image, max_width: int = 1280, quality: int = 78) -> str:
    """Resize preserving aspect ratio and encode to base64 JPEG for Ollama vision input."""
    img = image.convert("RGB")
    if img.width > max_width:
        ratio = max_width / float(img.width)
        new_height = max(1, int(round(img.height * ratio)))
        img = img.resize((max_width, new_height), Image.Resampling.BILINEAR, reducing_gap=2.0)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class MssCaptureBackend:
    """Cross-platform high-speed screen capture powered by `mss`."""

    def list_monitors(self) -> list[MonitorBounds]:
        import mss

        with mss.mss() as sct:
            result: list[MonitorBounds] = []
            # mss.monitors[0] is the combined virtual desktop; 1..N are physical displays.
            for idx, mon in enumerate(sct.monitors[1:], start=1):
                result.append(
                    MonitorBounds(
                        index=idx,
                        left=int(mon["left"]),
                        top=int(mon["top"]),
                        width=int(mon["width"]),
                        height=int(mon["height"]),
                    )
                )
            return result

    def grab_monitor(self, monitor_index: int = 1) -> tuple[Image.Image, MonitorBounds]:
        import mss

        with mss.mss() as sct:
            monitors = sct.monitors
            idx = monitor_index if 1 <= monitor_index < len(monitors) else 1
            mon = monitors[idx]
            raw = sct.grab(mon)
            image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            scale_x = raw.width / float(mon["width"]) if mon["width"] else 1.0
            scale_y = raw.height / float(mon["height"]) if mon["height"] else 1.0
            bounds = MonitorBounds(
                index=idx,
                left=int(mon["left"]),
                top=int(mon["top"]),
                width=int(mon["width"]),
                height=int(mon["height"]),
                scale_x=scale_x,
                scale_y=scale_y,
            )
            return image, bounds


class ScreenCapturer:
    """High-level capture service combining raw grabbing, grid annotation, and privacy checks."""

    def __init__(
        self,
        backend: ScreenCaptureBackend | None = None,
        window_title_fn=get_active_window_title,
    ) -> None:
        self.backend = backend or MssCaptureBackend()
        self.window_title_fn = window_title_fn

    def list_monitors(self) -> list[MonitorBounds]:
        return self.backend.list_monitors()

    def capture(
        self,
        monitor_index: int = 1,
        max_width: int = 1280,
        show_grid: bool = True,
        last_click: tuple[int, int] | None = None,
        jpeg_quality: int = 78,
        mask_rects: list[tuple[int, int, int, int]] | None = None,
        window_bounds: MonitorBounds | None = None,
    ) -> CapturedFrame:
        image, bounds = self.backend.grab_monitor(monitor_index)
        active_window = self.window_title_fn() or ""

        if window_bounds is not None:
            from .window_lock import crop_to_window

            image, bounds = crop_to_window(image, bounds, window_bounds)

        working = image
        if working.width > max_width:
            ratio = max_width / float(working.width)
            working = working.resize(
                (max_width, max(1, int(round(working.height * ratio)))),
                Image.Resampling.BILINEAR,
                reducing_gap=2.0,
            )

        if mask_rects:
            from .uia import mask_image_regions

            working = mask_image_regions(working, mask_rects)

        annotated = draw_coordinate_grid(working, last_click=last_click) if show_grid else working
        encoded = encode_jpeg_base64(annotated, max_width=max_width, quality=jpeg_quality)
        thumb = compute_thumbnail(working)

        return CapturedFrame(
            image=working,
            annotated_image=annotated,
            base64_jpeg=encoded,
            monitor=bounds,
            active_window=active_window,
            thumbnail=thumb,
        )
