"""Zero-dependency cross-platform Text-to-Speech (TTS) engine for STRATOS."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)


class SpeechEngine:
    """Speaks text aloud using the native OS speech synthesizer (Windows SAPI, macOS say, Linux espeak)."""

    def __init__(
        self,
        rate: int = 1,
        voice_name: str = "",
        on_speaking_changed: Callable[[bool], None] | None = None,
    ) -> None:
        self.rate = max(-5, min(5, int(rate)))
        self.voice_name = voice_name.strip()
        self._on_speaking_changed = on_speaking_changed
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def _build_command(self, text: str) -> tuple[list[str], dict[str, str]] | None:
        sys_name = platform.system()
        env = dict(os.environ)

        if sys_name == "Windows":
            # Pass text via env var so arbitrary punctuation/quotes never break PowerShell.
            env["STRATOS_TTS_TEXT"] = text
            env["STRATOS_TTS_VOICE"] = self.voice_name
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {self.rate}; "
                "if ($env:STRATOS_TTS_VOICE) { try { $s.SelectVoice($env:STRATOS_TTS_VOICE) } catch {} }; "
                "$s.Speak($env:STRATOS_TTS_TEXT)"
            )
            return (["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script], env)

        if sys_name == "Darwin":
            say_bin = shutil.which("say")
            if not say_bin:
                return None
            wpm = max(120, min(320, 195 + self.rate * 20))
            cmd = [say_bin, "-r", str(wpm)]
            if self.voice_name:
                cmd.extend(["-v", self.voice_name])
            cmd.append(text)
            return (cmd, env)

        # Linux: try espeak-ng, espeak, or spd-say
        for candidate in ("espeak-ng", "espeak", "spd-say"):
            bin_path = shutil.which(candidate)
            if bin_path:
                if candidate == "spd-say":
                    return ([bin_path, "--wait", text], env)
                wpm = max(110, min(300, 175 + self.rate * 18))
                return ([bin_path, "-s", str(wpm), text], env)
        return None

    def speak(self, text: str, blocking: bool = True) -> bool:
        """Speak text aloud. Returns True if speech started/completed, False if unavailable."""
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return False

        built = self._build_command(cleaned[:1000])
        if built is None:
            logger.info("No local TTS backend available on this system.")
            return False

        cmd, env = built

        def _run() -> None:
            proc: subprocess.Popen[str] | None = None
            try:
                self._set_speaking(True)
                kwargs: dict = {
                    "env": env,
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL,
                }
                if platform.system() == "Windows":
                    kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                with self._lock:
                    proc = subprocess.Popen(cmd, **kwargs)
                    self._proc = proc
                proc.wait()
            except Exception as exc:
                logger.warning("TTS speech failed: %s", exc)
            finally:
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                self._set_speaking(False)

        self.stop()
        if blocking:
            _run()
        else:
            threading.Thread(target=_run, daemon=True, name="stratos-tts").start()
        return True

    def stop(self) -> None:
        """Immediately interrupt any ongoing speech."""
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._set_speaking(False)

    def _set_speaking(self, speaking: bool) -> None:
        if self._speaking != speaking:
            self._speaking = speaking
            if self._on_speaking_changed is not None:
                try:
                    self._on_speaking_changed(speaking)
                except Exception:
                    pass
