"""Zero-dependency cross-platform Text-to-Speech (TTS) engine with low-latency persistent worker."""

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
    """Speaks text aloud using native OS TTS with a persistent Windows worker for <30ms start latency."""

    def __init__(
        self,
        rate: int = 2,
        voice_name: str = "",
        on_speaking_changed: Callable[[bool], None] | None = None,
    ) -> None:
        self.rate = max(-5, min(5, int(rate)))
        self.voice_name = voice_name.strip()
        self._on_speaking_changed = on_speaking_changed
        self._lock = threading.Lock()
        self._speak_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._win_worker: subprocess.Popen[str] | None = None
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def warmup(self) -> None:
        """Pre-start the persistent Windows PowerShell TTS worker so the first reply is instant."""
        if platform.system() == "Windows":
            with self._lock:
                self._ensure_win_worker_unlocked()

    def _ensure_win_worker_unlocked(self) -> subprocess.Popen[str] | None:
        if self._win_worker is not None and self._win_worker.poll() is None:
            return self._win_worker
        env = dict(os.environ)
        env["STRATOS_TTS_VOICE"] = self.voice_name
        ps_script = (
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {self.rate}; "
            "if ($env:STRATOS_TTS_VOICE) { try { $s.SelectVoice($env:STRATOS_TTS_VOICE) } catch {} }; "
            "[Console]::Out.WriteLine('READY'); [Console]::Out.Flush(); "
            "while (($line = [Console]::In.ReadLine()) -ne $null) { "
            "  if ($line.Length -gt 0) { $s.Speak($line) }; "
            "  [Console]::Out.WriteLine('DONE'); [Console]::Out.Flush() "
            "}"
        )
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            # Wait briefly for READY so the first speak() is guaranteed instant.
            if proc.stdout is not None:
                proc.stdout.readline()
            self._win_worker = proc
            return proc
        except Exception as exc:
            logger.warning("Failed to start persistent Windows TTS worker: %s", exc)
            self._win_worker = None
            return None

    def _build_oneshot_command(self, text: str) -> tuple[list[str], dict[str, str]] | None:
        sys_name = platform.system()
        env = dict(os.environ)

        if sys_name == "Darwin":
            say_bin = shutil.which("say")
            if not say_bin:
                return None
            wpm = max(130, min(340, 210 + self.rate * 20))
            cmd = [say_bin, "-r", str(wpm)]
            if self.voice_name:
                cmd.extend(["-v", self.voice_name])
            cmd.append(text)
            return (cmd, env)

        for candidate in ("espeak-ng", "espeak", "spd-say"):
            bin_path = shutil.which(candidate)
            if bin_path:
                if candidate == "spd-say":
                    return ([bin_path, "--wait", text], env)
                wpm = max(120, min(320, 185 + self.rate * 18))
                return ([bin_path, "-s", str(wpm), text], env)
        return None

    def speak(self, text: str, blocking: bool = True) -> bool:
        """Speak text aloud. Returns True if speech started/completed, False if unavailable."""
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return False
        payload = cleaned[:1000]

        if platform.system() == "Windows":
            def _run_win() -> None:
                with self._speak_lock:
                    try:
                        self._set_speaking(True)
                        with self._lock:
                            proc = self._ensure_win_worker_unlocked()
                        if proc is None or proc.stdin is None or proc.stdout is None:
                            return
                        proc.stdin.write(payload + "\n")
                        proc.stdin.flush()
                        proc.stdout.readline()
                    except Exception as exc:
                        logger.warning("Windows TTS speech failed: %s", exc)
                        self._kill_win_worker()
                    finally:
                        self._set_speaking(False)

            if blocking:
                _run_win()
            else:
                threading.Thread(target=_run_win, daemon=True, name="stratos-tts").start()
            return True

        built = self._build_oneshot_command(payload)
        if built is None:
            logger.info("No local TTS backend available on this system.")
            return False
        cmd, env = built

        def _run_unix() -> None:
            proc: subprocess.Popen[str] | None = None
            try:
                self._set_speaking(True)
                with self._lock:
                    proc = subprocess.Popen(
                        cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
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
            _run_unix()
        else:
            threading.Thread(target=_run_unix, daemon=True, name="stratos-tts").start()
        return True

    def _kill_win_worker(self) -> None:
        with self._lock:
            proc = self._win_worker
            self._win_worker = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def stop(self) -> None:
        """Immediately interrupt any ongoing speech."""
        self._kill_win_worker()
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
