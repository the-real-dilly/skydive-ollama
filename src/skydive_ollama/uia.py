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
    $out += @{ t = $ct; n = $name.Substring(0, [Math]::Min(48, $name.Length)); x = [int]($r.X + $r.Width / 2); y = [int]($r.Y + $r.Height / 2) }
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
    if platform.system() != "Windows":
        return []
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
            return []
        parsed = json.loads(raw)
        items = [parsed] if isinstance(parsed, dict) else parsed if isinstance(parsed, list) else []
        return _norm_elements(items, monitor, max_elements)
    except Exception as exc:
        logger.debug("UIA element scan skipped: %s", exc)
        return []
