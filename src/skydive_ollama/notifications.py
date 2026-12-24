"""Native desktop notifications and background countdown timers/reminders."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)

_ACTIVE_TIMERS: list[threading.Timer] = []


def send_notification(title: str, message: str) -> bool:
    """Display a native OS notification (Windows Balloon/Toast, macOS osascript, Linux notify-send)."""
    t = (title or "STRATOS").strip()[:80]
    m = (message or "").strip()[:300]
    if not m:
        return False

    sys_name = platform.system()
    try:
        if sys_name == "Windows":
            env = dict(os.environ)
            env["STRATOS_NOTIF_TITLE"] = t
            env["STRATOS_NOTIF_MSG"] = m
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "Add-Type -AssemblyName System.Drawing; "
                "$n = New-Object System.Windows.Forms.NotifyIcon; "
                "$n.Icon = [System.Drawing.SystemIcons]::Information; "
                "$n.Visible = $true; "
                "$n.ShowBalloonTip(6000, $env:STRATOS_NOTIF_TITLE, $env:STRATOS_NOTIF_MSG, "
                "[System.Windows.Forms.ToolTipIcon]::Info); "
                "Start-Sleep -Seconds 6; $n.Dispose()"
            )
            subprocess.Popen(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return True

        if sys_name == "Darwin":
            esc_t = t.replace('"', '\\"')
            esc_m = m.replace('"', '\\"')
            subprocess.Popen(
                ["osascript", "-e", f'display notification "{esc_m}" with title "{esc_t}"'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True

        if shutil.which("notify-send"):
            subprocess.Popen(
                ["notify-send", t, m],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
    except Exception as exc:
        logger.warning("Desktop notification failed: %s", exc)
    return False


def schedule_reminder(
    seconds: float,
    message: str,
    title: str = "STRATOS Reminder",
    on_fire: Callable[[str, str], None] | None = None,
) -> threading.Timer:
    """Schedule a background reminder notification after `seconds`."""
    delay = max(1.0, float(seconds))
    fire_fn = on_fire or (lambda t, m: send_notification(t, m))

    def _trigger() -> None:
        try:
            fire_fn(title, message)
        finally:
            if timer in _ACTIVE_TIMERS:
                _ACTIVE_TIMERS.remove(timer)

    timer = threading.Timer(delay, _trigger)
    timer.daemon = True
    timer.name = "stratos-reminder"
    _ACTIVE_TIMERS.append(timer)
    timer.start()
    return timer
