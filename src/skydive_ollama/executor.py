"""Cross-platform desktop action executor with speed profiles and overlay cursor feedback."""

from __future__ import annotations

import logging
import platform
import time
from collections.abc import Callable
from typing import Any, Protocol

from .config import SpeedProfile
from .models import ActionSpec, MonitorBounds
from .safety import HumanInputTracker

logger = logging.getLogger(__name__)

# Normalize common LLM key names to PyAutoGUI key identifiers.
_KEY_ALIASES: dict[str, str] = {
    "cmd": "command" if platform.system() == "Darwin" else "win",
    "command": "command" if platform.system() == "Darwin" else "win",
    "super": "command" if platform.system() == "Darwin" else "win",
    "meta": "command" if platform.system() == "Darwin" else "win",
    "control": "ctrl",
    "return": "enter",
    "esc": "escape",
    "del": "delete",
    "bs": "backspace",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "spacebar": "space",
}


def normalize_key_name(key: str) -> str:
    k = key.strip().lower()
    return _KEY_ALIASES.get(k, k)


class DesktopBackend(Protocol):
    """Low-level OS mouse & keyboard driver protocol."""

    def move_to(self, x: int, y: int, duration: float) -> None: ...
    def click(self, x: int, y: int, button: str, clicks: int, interval: float = 0.045) -> None: ...
    def drag_to(self, x: int, y: int, to_x: int, to_y: int, duration: float, button: str) -> None: ...
    def type_text(
        self, text: str, interval: float, press_enter: bool, use_paste: bool = False
    ) -> None: ...
    def press_keys(self, keys: list[str]) -> None: ...
    def scroll(self, x: int, y: int, dx: int, dy: int, move_duration: float = 0.04) -> None: ...


class PyAutoGuiBackend:
    """Real cross-platform mouse and keyboard driver backed by PyAutoGUI."""

    def __init__(self) -> None:
        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.0
        pyautogui.MINIMUM_DURATION = 0.0
        pyautogui.MINIMUM_SLEEP = 0.0
        self._pg = pyautogui

    def move_to(self, x: int, y: int, duration: float) -> None:
        if duration <= 0:
            self._pg.moveTo(x, y)
        else:
            self._pg.moveTo(x, y, duration=duration, tween=self._pg.easeOutQuad)

    def click(self, x: int, y: int, button: str, clicks: int, interval: float = 0.045) -> None:
        self._pg.click(x=x, y=y, button=button, clicks=clicks, interval=interval)

    def drag_to(self, x: int, y: int, to_x: int, to_y: int, duration: float, button: str) -> None:
        self._pg.moveTo(x, y, duration=min(0.2, duration))
        self._pg.dragTo(to_x, to_y, duration=max(0.15, duration), button=button)

    def _paste_text(self, text: str) -> bool:
        """Paste via clipboard (instant for long text); restore previous clipboard."""
        try:
            import pyperclip
        except Exception:
            return False
        try:
            previous = pyperclip.paste()
        except Exception:
            previous = None
        try:
            pyperclip.copy(text)
            time.sleep(0.04)
            mod = "command" if platform.system() == "Darwin" else "ctrl"
            self._pg.hotkey(mod, "v", interval=0.03)
            time.sleep(0.12)
        except Exception:
            return False
        finally:
            if previous is not None:
                try:
                    pyperclip.copy(previous)
                except Exception:
                    pass
        return True

    def type_text(
        self, text: str, interval: float, press_enter: bool, use_paste: bool = False
    ) -> None:
        pasted = False
        if use_paste and len(text) >= 12 and "\n" not in text:
            pasted = self._paste_text(text)
        if pasted:
            pass
        # Handle ASCII via write() and fall back gracefully for unicode lines.
        elif text.isascii():
            self._pg.write(text, interval=interval)
        else:
            for ch in text:
                if ch == "\n":
                    self._pg.press("enter")
                else:
                    self._pg.write(ch, interval=0.0)
                if interval > 0:
                    time.sleep(interval)
        if press_enter:
            # Brief pause so Electron/web inputs (e.g. Discord) commit text before Enter submits.
            time.sleep(0.08)
            self._pg.press("enter")

    def press_keys(self, keys: list[str]) -> None:
        normalized = [normalize_key_name(k) for k in keys if k.strip()]
        if not normalized:
            return
        if len(normalized) == 1:
            self._pg.press(normalized[0])
        else:
            self._pg.hotkey(*normalized)

    def scroll(self, x: int, y: int, dx: int, dy: int, move_duration: float = 0.04) -> None:
        self._pg.moveTo(x, y, duration=move_duration) if move_duration > 0 else self._pg.moveTo(x, y)
        if dy != 0:
            self._pg.scroll(dy, x=x, y=y)
        if dx != 0 and hasattr(self._pg, "hscroll"):
            self._pg.hscroll(dx, x=x, y=y)


class DesktopExecutor:
    """Executes normalized ActionSpecs on a target monitor with visual cursor telemetry."""

    def __init__(
        self,
        backend: DesktopBackend | None = None,
        tracker: HumanInputTracker | None = None,
        on_cursor_preview: Callable[[int, int, str], None] | None = None,
        speech: Any = None,
        memory: Any = None,
    ) -> None:
        self._backend = backend
        self.tracker = tracker
        self.on_cursor_preview = on_cursor_preview
        self.speech = speech
        self.memory = memory

    @property
    def backend(self) -> DesktopBackend:
        if self._backend is None:
            self._backend = PyAutoGuiBackend()
        return self._backend

    def execute(
        self,
        action: ActionSpec,
        monitor: MonitorBounds,
        speed: SpeedProfile,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[str, tuple[int, int] | None]:
        """Execute a desktop action and return (result_summary, last_click_norm_coords)."""
        is_cancelled = cancel_check or (lambda: False)
        if is_cancelled():
            return "Cancelled before execution.", None

        t = action.type
        if t == "click":
            if action.x is None or action.y is None:
                raise ValueError("click action requires x and y coordinates")
            sx, sy = monitor.norm_to_screen(action.x, action.y)
            if self.on_cursor_preview:
                self.on_cursor_preview(action.x, action.y, action.short_description())
            if self.tracker:
                self.tracker.register_synthetic_mouse(
                    sx, sy, duration_s=speed.move_duration_s + speed.pre_click_pause_s + 0.15
                )
            self.backend.move_to(sx, sy, duration=speed.move_duration_s)
            if is_cancelled():
                return "Cancelled before click.", None
            if speed.pre_click_pause_s > 0:
                time.sleep(speed.pre_click_pause_s)
            if is_cancelled():
                return "Cancelled before click.", None
            self.backend.click(
                sx, sy, button=action.button, clicks=action.clicks, interval=speed.click_interval_s
            )
            return f"Executed {action.short_description()} (screen {sx}, {sy}).", (action.x, action.y)

        if t == "move":
            if action.x is None or action.y is None:
                raise ValueError("move action requires x and y coordinates")
            sx, sy = monitor.norm_to_screen(action.x, action.y)
            if self.on_cursor_preview:
                self.on_cursor_preview(action.x, action.y, "Moving cursor")
            if self.tracker:
                self.tracker.register_synthetic_mouse(sx, sy, duration_s=speed.move_duration_s)
            self.backend.move_to(sx, sy, duration=speed.move_duration_s)
            return f"Moved cursor to ({action.x}, {action.y}).", None

        if t == "drag":
            if None in (action.x, action.y, action.to_x, action.to_y):
                raise ValueError("drag action requires x, y, to_x, and to_y")
            sx, sy = monitor.norm_to_screen(action.x, action.y)  # type: ignore[arg-type]
            tx, ty = monitor.norm_to_screen(action.to_x, action.to_y)  # type: ignore[arg-type]
            if self.on_cursor_preview:
                self.on_cursor_preview(action.to_x, action.to_y, "Dragging")  # type: ignore[arg-type]
            drag_dur = max(0.25, speed.move_duration_s * 1.4)
            if self.tracker:
                self.tracker.register_synthetic_mouse(tx, ty, duration_s=drag_dur + 0.25)
            self.backend.drag_to(sx, sy, tx, ty, duration=drag_dur, button=action.button)
            return f"Dragged from ({action.x}, {action.y}) to ({action.to_x}, {action.to_y}).", (
                action.to_x,  # type: ignore[return-value]
                action.to_y,
            )

        if t == "type_text":
            text = action.text or ""
            est_dur = len(text) * speed.typing_interval_s + 0.5
            if self.tracker:
                self.tracker.register_synthetic_keyboard(duration_s=est_dur)
            self.backend.type_text(
                text,
                interval=speed.typing_interval_s,
                press_enter=action.press_enter,
                use_paste=speed.use_clipboard_paste,
            )
            return f"Typed {len(text)} characters.", None

        if t == "press_key":
            if self.tracker:
                self.tracker.register_synthetic_keyboard(duration_s=0.25)
            self.backend.press_keys(action.keys)
            return f"Pressed {'+'.join(action.keys)}.", None

        if t == "scroll":
            nx = 500 if action.x is None else action.x
            ny = 500 if action.y is None else action.y
            sx, sy = monitor.norm_to_screen(nx, ny)
            if self.tracker:
                self.tracker.register_synthetic_mouse(sx, sy, duration_s=0.3)
            self.backend.scroll(
                sx, sy, dx=action.dx, dy=action.dy, move_duration=speed.scroll_move_duration_s
            )
            return f"Scrolled (dx={action.dx}, dy={action.dy}) at ({nx}, {ny}).", None

        if t == "wait":
            deadline = time.monotonic() + action.seconds
            while time.monotonic() < deadline:
                if is_cancelled():
                    return "Wait cancelled.", None
                time.sleep(min(0.1, max(0.01, deadline - time.monotonic())))
            return f"Waited {action.seconds:.1f}s.", None

        if t == "speak":
            text = (action.text or "").strip()
            if not text:
                return "Nothing to speak.", None
            if self.speech is None:
                from .tts import SpeechEngine

                self.speech = SpeechEngine()
            ok = self.speech.speak(text, blocking=False)
            if ok:
                return f'Spoke aloud: "{text[:80]}".', None
            return "TTS backend not available on this system.", None

        if t == "open_url":
            import webbrowser
            from urllib.parse import urlparse

            raw_url = (action.url or action.text or "").strip()
            if not raw_url:
                return "No URL provided for open_url.", None
            if "://" not in raw_url:
                raw_url = f"https://{raw_url}"
            scheme = urlparse(raw_url).scheme.lower()
            allowed_schemes = {
                "http",
                "https",
                "discord",
                "zoommtg",
                "msteams",
                "facetime",
                "facetime-audio",
                "mailto",
            }
            if scheme not in allowed_schemes:
                return f"Blocked unsupported URL scheme '{scheme}'.", None
            webbrowser.open(raw_url)
            return f"Opened {raw_url}.", None

        if t == "generate_image":
            from .image_gen import copy_image_to_clipboard, generate_image_file

            prompt = (action.text or action.label or "").strip()
            if not prompt:
                return "No image prompt provided for generate_image.", None
            img_path, engine = generate_image_file(prompt)
            copied = copy_image_to_clipboard(img_path)
            mod = "command" if platform.system() == "Darwin" else "ctrl"
            click_xy: tuple[int, int] | None = None
            if action.x is not None and action.y is not None:
                sx, sy = monitor.norm_to_screen(action.x, action.y)
                if self.tracker:
                    self.tracker.register_synthetic_mouse(sx, sy, duration_s=speed.move_duration_s + 0.1)
                self.backend.move_to(sx, sy, duration=speed.move_duration_s)
                self.backend.click(sx, sy, button="left", clicks=1, interval=speed.click_interval_s)
                click_xy = (action.x, action.y)
                time.sleep(0.1)
            if copied:
                if self.tracker:
                    self.tracker.register_synthetic_keyboard(duration_s=0.6)
                self.backend.press_keys([mod, "v"])
                if action.press_enter:
                    # Wait briefly for Discord / chat apps to attach the pasted image before Enter.
                    time.sleep(0.55)
                    self.backend.press_keys(["enter"])
                    return f"Generated image ({engine}) at {img_path}, pasted, and sent.", click_xy
                return f"Generated image ({engine}) at {img_path} and pasted from clipboard.", click_xy
            return f"Generated image ({engine}) saved to {img_path} (clipboard copy unavailable).", click_xy

        if t == "copy":
            mod = "command" if platform.system() == "Darwin" else "ctrl"
            if action.text:
                try:
                    import pyperclip

                    pyperclip.copy(action.text)
                    return f"Copied {len(action.text)} characters to clipboard.", None
                except Exception as exc:
                    return f"Clipboard copy failed: {exc}", None
            if action.x is not None and action.y is not None:
                sx, sy = monitor.norm_to_screen(action.x, action.y)
                if self.tracker:
                    self.tracker.register_synthetic_mouse(sx, sy, duration_s=speed.move_duration_s + 0.1)
                self.backend.move_to(sx, sy, duration=speed.move_duration_s)
                self.backend.click(sx, sy, button="left", clicks=1, interval=speed.click_interval_s)
                time.sleep(0.05)
            if self.tracker:
                self.tracker.register_synthetic_keyboard(duration_s=0.3)
            self.backend.press_keys([mod, "c"])
            time.sleep(0.08)
            snippet = ""
            try:
                import pyperclip

                snippet = (pyperclip.paste() or "").strip()
            except Exception:
                pass
            if snippet:
                return f'Copied to clipboard: "{snippet[:200]}"', None
            return "Pressed Copy (Ctrl/Cmd+C).", None

        if t == "paste":
            mod = "command" if platform.system() == "Darwin" else "ctrl"
            if action.text:
                try:
                    import pyperclip

                    pyperclip.copy(action.text)
                    time.sleep(0.04)
                except Exception:
                    pass
            click_xy = None
            if action.x is not None and action.y is not None:
                sx, sy = monitor.norm_to_screen(action.x, action.y)
                if self.tracker:
                    self.tracker.register_synthetic_mouse(sx, sy, duration_s=speed.move_duration_s + 0.1)
                self.backend.move_to(sx, sy, duration=speed.move_duration_s)
                self.backend.click(sx, sy, button="left", clicks=1, interval=speed.click_interval_s)
                click_xy = (action.x, action.y)
                time.sleep(0.06)
            if self.tracker:
                self.tracker.register_synthetic_keyboard(duration_s=0.35)
            self.backend.press_keys([mod, "v"])
            if action.press_enter:
                time.sleep(0.12)
                self.backend.press_keys(["enter"])
                return "Pasted from clipboard and pressed Enter.", click_xy
            return "Pasted from clipboard.", click_xy

        if t == "open_app":
            import os
            import subprocess
            from pathlib import Path

            raw = (action.text or action.label or "").strip()
            if not raw:
                return "No app name provided for open_app.", None
            sys_name = platform.system()
            low = raw.lower()
            try:
                if sys_name == "Windows":
                    win_aliases = {
                        "edge": "msedge",
                        "microsoft edge": "msedge",
                        "chrome": "chrome",
                        "google chrome": "chrome",
                        "firefox": "firefox",
                        "notepad": "notepad",
                        "calculator": "calc",
                        "calc": "calc",
                        "explorer": "explorer",
                        "terminal": "wt",
                        "powershell": "powershell",
                        "cmd": "cmd",
                        "code": "code",
                        "vscode": "code",
                        "spotify": "spotify:",
                        "discord": "discord:",
                        "settings": "ms-settings:",
                    }
                    target = win_aliases.get(low, raw)
                    if low == "discord":
                        upd = Path(os.environ.get("LOCALAPPDATA", "")) / "Discord" / "Update.exe"
                        if upd.exists():
                            subprocess.Popen([str(upd), "--processStart", "Discord.exe"])
                            return "Launched Discord.", None
                    subprocess.Popen(
                        ["cmd", "/c", "start", "", target],
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                elif sys_name == "Darwin":
                    subprocess.Popen(["open", "-a", raw])
                else:
                    subprocess.Popen([raw])
                return f"Launched app '{raw}'.", None
            except Exception as exc:
                return f"Failed to launch app '{raw}': {exc}", None

        if t == "fetch_url":
            import re
            from urllib.parse import urlparse

            import httpx

            raw_url = (action.url or action.text or "").strip()
            if not raw_url:
                return "No URL provided for fetch_url.", None
            if "://" not in raw_url:
                raw_url = f"https://{raw_url}"
            if urlparse(raw_url).scheme.lower() not in ("http", "https"):
                return "fetch_url only supports http:// and https:// URLs.", None
            try:
                resp = httpx.get(
                    raw_url,
                    follow_redirects=True,
                    timeout=12.0,
                    headers={"User-Agent": "STRATOS/0.3"},
                )
                resp.raise_for_status()
                body = resp.text
                body = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", body)
                body = re.sub(r"(?s)<[^>]+>", " ", body)
                body = " ".join(body.split())
                return f"Fetched {raw_url} ({resp.status_code}): {body[:1200]}", None
            except Exception as exc:
                return f"Failed to fetch {raw_url}: {exc}", None

        if t == "run_command":
            import subprocess

            cmd_str = (action.text or "").strip()
            if not cmd_str:
                return "No command provided for run_command.", None
            try:
                proc = subprocess.run(
                    cmd_str,
                    shell=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15.0,
                )
                out = (proc.stdout or "").strip()
                err = (proc.stderr or "").strip()
                combined = "\n".join(p for p in (out, err) if p)[:1200]
                return f"Command exited {proc.returncode}: {combined or '(no output)'}", None
            except subprocess.TimeoutExpired:
                return "Command timed out after 15s.", None
            except Exception as exc:
                return f"Command failed: {exc}", None

        if t == "remember":
            fact = (action.text or "").strip()
            if not fact:
                return "Nothing to remember.", None
            if self.memory is None:
                from .memory import LongTermMemory

                self.memory = LongTermMemory()
            added = self.memory.add(fact)
            return (
                f'Saved to long-term memory: "{fact[:100]}"'
                if added
                else f'Already remembered: "{fact[:100]}"'
            ), None

        if t == "read_file":
            from pathlib import Path

            raw_p = (action.path or action.text or "").strip()
            if not raw_p:
                return "No path provided for read_file.", None
            target = Path(raw_p).expanduser()
            if not target.exists() or not target.is_file():
                return f"File not found: {target}", None
            try:
                if target.suffix.lower() == ".pdf":
                    try:
                        from pypdf import PdfReader

                        reader = PdfReader(str(target))
                        content = "\n".join((pg.extract_text() or "") for pg in reader.pages[:15])
                    except Exception:
                        content = "(Install pypdf to extract PDF text.)"
                else:
                    content = target.read_text(encoding="utf-8", errors="replace")
                return f"File {target} ({len(content)} chars):\n{content[:2500]}", None
            except Exception as exc:
                return f"Failed to read {target}: {exc}", None

        if t == "write_file":
            from pathlib import Path

            raw_p = (action.path or "").strip()
            if not raw_p:
                return "No path provided for write_file.", None
            target = Path(raw_p).expanduser()
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                data = action.text or ""
                target.write_text(data, encoding="utf-8")
                return f"Wrote {len(data)} characters to {target}.", None
            except Exception as exc:
                return f"Failed to write {target}: {exc}", None

        if t == "list_files":
            from pathlib import Path

            raw_p = (action.path or action.text or "").strip()
            target = Path(raw_p).expanduser() if raw_p else Path.home()
            if not target.exists() or not target.is_dir():
                return f"Directory not found: {target}", None
            try:
                entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                lines = []
                for e in entries[:40]:
                    if e.is_dir():
                        lines.append(f"[DIR]  {e.name}/")
                    else:
                        sz = e.stat().st_size
                        lines.append(f"[FILE] {e.name} ({sz} B)")
                more = f"\n... ({len(entries) - 40} more)" if len(entries) > 40 else ""
                return f"Directory {target}:\n" + "\n".join(lines) + more, None
            except Exception as exc:
                return f"Failed to list {target}: {exc}", None

        if t == "web_search":
            from .web_search import format_search_results, search_web

            query = (action.text or "").strip()
            if not query:
                return "No query provided for web_search.", None
            try:
                results = search_web(query, max_results=5)
                return format_search_results(query, results), None
            except Exception as exc:
                return f"Web search failed: {exc}", None

        if t == "notify":
            from .notifications import send_notification

            msg = (action.text or "").strip()
            title = (action.label or "STRATOS").strip()
            if not msg:
                return "No message provided for notify.", None
            ok = send_notification(title, msg)
            return f'Sent notification "{title}: {msg[:80]}"' if ok else "Notification unavailable.", None

        if t == "set_timer":
            from .notifications import schedule_reminder

            msg = (action.text or "Timer finished!").strip()
            title = (action.label or "STRATOS Reminder").strip()
            secs = max(1.0, float(action.seconds))
            schedule_reminder(secs, msg, title=title)
            mins = secs / 60.0
            when = f"{mins:.1f} min" if secs >= 60 else f"{secs:.0f}s"
            return f'Reminder set for {when}: "{msg}"', None

        if t == "save_screenshot":
            from pathlib import Path

            from .capture import ScreenCapturer
            from .image_gen import copy_image_to_clipboard

            desktop = Path.home() / "Desktop"
            out_dir = desktop if desktop.exists() else Path.home()
            out_path = out_dir / f"STRATOS_{int(time.time())}.png"
            try:
                frame = ScreenCapturer().capture(
                    monitor_index=monitor.index or 1,
                    max_width=3840,
                    show_grid=False,
                )
                frame.image.save(out_path, format="PNG")
                copied = copy_image_to_clipboard(out_path)
                extra = " and copied to clipboard" if copied else ""
                return f"Saved screenshot to {out_path}{extra}.", None
            except Exception as exc:
                return f"Screenshot failed: {exc}", None

        if t == "save_skill":
            from .skills import save_skill_playbook

            name = (action.label or action.path or "custom_skill").strip()
            content = (action.text or "").strip()
            if not content:
                return "No playbook content provided for save_skill.", None
            saved = save_skill_playbook(name, content)
            return f"Saved custom skill playbook to {saved}.", None

        return f"No-op for action type '{t}'.", None
