"""Window-Lock mode: enumerate open desktop windows and lock capture/clicks to a single window."""

from __future__ import annotations

import logging
import platform

from PIL import Image

from .models import MonitorBounds

logger = logging.getLogger(__name__)


def list_open_windows() -> list[tuple[str, MonitorBounds]]:
    """Return visible titled windows as (title, MonitorBounds). Uses Win32 ctypes on Windows."""
    if platform.system() != "Windows":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        results: list[tuple[str, MonitorBounds]] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title or "STRATOS" in title:
                return True
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            w = rect.right - rect.left
            h = rect.bottom - rect.top
            if w < 120 or h < 80:
                return True
            results.append(
                (title, MonitorBounds(index=0, left=rect.left, top=rect.top, width=w, height=h))
            )
            return True

        user32.EnumWindows(_enum_cb, 0)
        return results
    except Exception as exc:
        logger.debug("Window enumeration failed: %s", exc)
        return []


def find_window_bounds(query: str) -> tuple[str, MonitorBounds] | None:
    """Find the first visible window whose title contains `query` (case-insensitive)."""
    needle = query.strip().lower()
    if not needle:
        return None
    for title, bounds in list_open_windows():
        if needle in title.lower():
            return title, bounds
    return None


def crop_to_window(
    image: Image.Image,
    monitor: MonitorBounds,
    window: MonitorBounds,
) -> tuple[Image.Image, MonitorBounds]:
    """Crop a full-monitor PIL image to the intersection with `window` and return (cropped, bounds)."""
    inter_left = max(monitor.left, window.left)
    inter_top = max(monitor.top, window.top)
    inter_right = min(monitor.left + monitor.width, window.left + window.width)
    inter_bottom = min(monitor.top + monitor.height, window.top + window.height)
    if inter_right - inter_left < 40 or inter_bottom - inter_top < 40:
        return image, monitor

    scale_x = image.width / float(monitor.width)
    scale_y = image.height / float(monitor.height)
    x0 = max(0, int(round((inter_left - monitor.left) * scale_x)))
    y0 = max(0, int(round((inter_top - monitor.top) * scale_y)))
    x1 = min(image.width, int(round((inter_right - monitor.left) * scale_x)))
    y1 = min(image.height, int(round((inter_bottom - monitor.top) * scale_y)))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return image, monitor

    cropped = image.crop((x0, y0, x1, y1))
    cropped_bounds = MonitorBounds(
        index=monitor.index,
        left=inter_left,
        top=inter_top,
        width=inter_right - inter_left,
        height=inter_bottom - inter_top,
    )
    return cropped, cropped_bounds
