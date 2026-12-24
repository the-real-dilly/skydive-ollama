"""Fast Windows UI Automation (UIA) element extractor for laser-accurate click grounding."""

from __future__ import annotations

import json
import logging
import platform
import subprocess

from .models import MonitorBounds

logger = logging.getLogger(__name__)

_PS_UIA_SCRIPT = r"""
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::FocusedElement
if ($null -eq $root) { exit 0 }
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$win = $root
while ($null -ne $win) {
    $parent = $walker.GetParent($win)
    if ($null -eq $parent -or $parent -eq [System.Windows.Automation.AutomationElement]::RootElement) { break }
    $win = $parent
}
$cond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::IsOffscreenProperty, $false
)
$els = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
$out = @()
$allowed = @('Button','Edit','TabItem','MenuItem','Hyperlink','CheckBox','ComboBox','ListItem')
for ($i = 0; $i -lt $els.Count -and $out.Count -lt 32; $i++) {
    $e = $els.Item($i)
    $ct = $e.Current.ControlType.ProgrammaticName -replace '^ControlType\.',''
    if ($allowed -notcontains $ct) { continue }
    $name = ($e.Current.Name -replace '\s+',' ').Trim()
    if (-not $name) { continue }
    $r = $e.Current.BoundingRectangle
    if ($r.Width -lt 4 -or $r.Height -lt 4 -or [double]::IsInfinity($r.X)) { continue }
    $out += @{ t = $ct; n = $name.Substring(0, [Math]::Min(48, $name.Length)); x = [int]($r.X + $r.Width / 2); y = [int]($r.Y + $r.Height / 2); rx = [int]$r.X; ry = [int]$r.Y; rw = [int]$r.Width; rh = [int]$r.Height }
}
$out | ConvertTo-Json -Compress
"""


def _norm_elements(raw_items: list[dict], monitor: MonitorBounds, max_elements: int) -> list[str]:
    """Convert raw screen-pixel UIA items into normalized 0-1000 coordinate labels."""
    lines: list[str] = []
    seen: set[tuple[str, int, int]] = set()
    for item in raw_items:
        if len(lines) >= max_elements:
            break
        try:
            sx = int(item["x"])
            sy = int(item["y"])
            name = str(item.get("n") or "").strip()
            ctype = str(item.get("t") or "Control").strip()
            if not name:
                continue
            if not (
                monitor.left <= sx <= monitor.left + monitor.width
                and monitor.top <= sy <= monitor.top + monitor.height
            ):
                continue
            nx = max(0, min(1000, int(round(((sx - monitor.left) / monitor.width) * 1000))))
            ny = max(0, min(1000, int(round(((sy - monitor.top) / monitor.height) * 1000))))
            key = (name.lower(), nx // 10, ny // 10)
            if key in seen:
                continue
            seen.add(key)
            lines.append(f'{ctype} "{name}" at ({nx}, {ny})')
        except Exception:
            continue
    return lines


def collect_ui_elements(
    monitor: MonitorBounds,
    max_elements: int = 24,
    timeout_s: float = 0.45,
) -> list[str]:
    """Return interactive UI elements in the focused window with 0-1000 coords (Windows only)."""
    lines, _boxes = collect_ui_elements_and_boxes(monitor, max_elements=max_elements, timeout_s=timeout_s)
    return lines


def collect_ui_elements_and_boxes(
    monitor: MonitorBounds,
    max_elements: int = 24,
    timeout_s: float = 0.45,
) -> tuple[list[str], list[tuple[int, int, int, int, str]]]:
    """Return (text_labels, normalized_boxes[(nx, ny, nw, nh, label)]) for UIA controls."""
    if platform.system() != "Windows":
        return [], []
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", _PS_UIA_SCRIPT],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        raw = proc.stdout.strip()
        if not raw:
            return [], []
        parsed = json.loads(raw)
        items = [parsed] if isinstance(parsed, dict) else parsed if isinstance(parsed, list) else []
        lines = _norm_elements(items, monitor, max_elements)
        boxes: list[tuple[int, int, int, int, str]] = []
        for it in items[:max_elements]:
            try:
                rx = int(it.get("rx", it["x"]))
                ry = int(it.get("ry", it["y"]))
                rw = max(8, int(it.get("rw", 40)))
                rh = max(8, int(it.get("rh", 20)))
                nx = max(0, min(1000, int(round(((rx - monitor.left) / monitor.width) * 1000))))
                ny = max(0, min(1000, int(round(((ry - monitor.top) / monitor.height) * 1000))))
                nw = max(4, min(1000 - nx, int(round((rw / monitor.width) * 1000))))
                nh = max(4, min(1000 - ny, int(round((rh / monitor.height) * 1000))))
                lbl = f"{it.get('t', '')}: {it.get('n', '')}".strip(": ")[:28]
                boxes.append((nx, ny, nw, nh, lbl))
            except Exception:
                continue
        return lines, boxes
    except Exception as exc:
        logger.debug("UIA element scan skipped: %s", exc)
        return [], []


_PS_PW_SCRIPT = r"""
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::FocusedElement
if ($null -eq $root) { exit 0 }
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$win = $root
while ($null -ne $win) {
    $parent = $walker.GetParent($win)
    if ($null -eq $parent -or $parent -eq [System.Windows.Automation.AutomationElement]::RootElement) { break }
    $win = $parent
}
$cond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::IsPasswordProperty, $true
)
$els = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
$out = @()
for ($i = 0; $i -lt $els.Count -and $out.Count -lt 12; $i++) {
    $r = $els.Item($i).Current.BoundingRectangle
    if ($r.Width -lt 4 -or $r.Height -lt 4 -or [double]::IsInfinity($r.X)) { continue }
    $out += @{ x = [int]$r.X; y = [int]$r.Y; w = [int]$r.Width; h = [int]$r.Height }
}
$out | ConvertTo-Json -Compress
"""


def collect_password_rects(
    monitor: MonitorBounds, timeout_s: float = 0.25
) -> list[tuple[int, int, int, int]]:
    """Return normalized (0-1000) (x, y, w, h) rectangles for visible password inputs on Windows."""
    if platform.system() != "Windows":
        return []
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", _PS_PW_SCRIPT],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        raw = proc.stdout.strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        items = [parsed] if isinstance(parsed, dict) else parsed if isinstance(parsed, list) else []
        rects: list[tuple[int, int, int, int]] = []
        for it in items:
            x = max(0, min(1000, int(round(((int(it["x"]) - monitor.left) / monitor.width) * 1000))))
            y = max(0, min(1000, int(round(((int(it["y"]) - monitor.top) / monitor.height) * 1000))))
            w = max(1, min(1000 - x, int(round((int(it["w"]) / monitor.width) * 1000))))
            h = max(1, min(1000 - y, int(round((int(it["h"]) / monitor.height) * 1000))))
            rects.append((x, y, w, h))
        return rects
    except Exception:
        return []


def mask_image_regions(image, rects: list[tuple[int, int, int, int]]):
    """Paint solid black redaction boxes over normalized (0-1000) rects on a PIL Image."""
    if not rects:
        return image
    from PIL import ImageDraw

    masked = image.copy()
    draw = ImageDraw.Draw(masked)
    w_px, h_px = masked.size
    for nx, ny, nw, nh in rects:
        x0 = int(round((nx / 1000.0) * w_px))
        y0 = int(round((ny / 1000.0) * h_px))
        x1 = int(round(((nx + nw) / 1000.0) * w_px))
        y1 = int(round(((ny + nh) / 1000.0) * h_px))
        draw.rectangle((x0, y0, max(x0 + 4, x1), max(y0 + 4, y1)), fill=(0, 0, 0))
    return masked
