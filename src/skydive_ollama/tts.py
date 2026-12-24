"""Text-to-Speech engine supporting direct audio routing into Discord voice (e.g. VB-Cable)."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_VIRTUAL_CABLE_HINTS = (
    "cable input",
    "vb-audio virtual cable",
    "voicemeeter input",
    "voicemeeter aux input",
    "blackhole",
    "virtual audio",
)


def list_output_devices() -> list[tuple[int, str]]:
    """Return available audio playback devices as (device_index, name)."""
    try:
        import sounddevice as sd

        out: list[tuple[int, str]] = []
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_output_channels", 0) > 0:
                out.append((idx, str(dev.get("name", f"Device {idx}"))))
        return out
    except Exception:
        return []


def find_discord_output_device(preferred: str = "") -> tuple[int, str] | None:
    """Resolve the playback device to route TTS into Discord voice (user choice or auto virtual cable)."""
    devices = list_output_devices()
    if not devices:
        return None
    pref = preferred.strip().lower()
    if pref:
        for idx, name in devices:
            if pref in name.lower():
                return idx, name
        return None
    for idx, name in devices:
        low = name.lower()
        if any(hint in low for hint in _VIRTUAL_CABLE_HINTS):
            return idx, name
    return None


class SpeechEngine:
    """Synthesizes speech and routes it to Discord voice (virtual cable) or default speakers."""

    def __init__(
        self,
        rate: int = 2,
        voice_name: str = "",
        output_device: str = "",
        on_speaking_changed: Callable[[bool], None] | None = None,
    ) -> None:
        self.rate = max(-5, min(5, int(rate)))
        self.voice_name = voice_name.strip()
        self.output_device = output_device.strip()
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
        """Pre-start the persistent Windows PowerShell SAPI worker for instant synthesis."""
        if platform.system() == "Windows":
            with self._lock:
                self._ensure_win_worker_unlocked()

    def _ensure_win_worker_unlocked(self) -> subprocess.Popen[str] | None:
        if self._win_worker is not None and self._win_worker.poll() is None:
            return self._win_worker
        env = dict(os.environ)
        env["STRATOS_TTS_VOICE"] = self.voice_name
        # Protocol per line on stdin:
        #   SPEAK|<text>             -> speak to default audio device
        #   WAV|<path>|<text>        -> render WAV file silently (for routing to virtual cable)
        ps_script = (
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {self.rate}; "
            "if ($env:STRATOS_TTS_VOICE) { try { $s.SelectVoice($env:STRATOS_TTS_VOICE) } catch {} }; "
            "[Console]::Out.WriteLine('READY'); [Console]::Out.Flush(); "
            "while (($line = [Console]::In.ReadLine()) -ne $null) { "
            "  if ($line.StartsWith('WAV|')) { "
            "    $parts = $line.Split('|', 3); "
            "    if ($parts.Length -eq 3) { "
            "      $s.SetOutputToWaveFile($parts[1]); "
            "      $s.Speak($parts[2]); "
            "      $s.SetOutputToNull() "
            "    } "
            "  } elseif ($line.StartsWith('SPEAK|')) { "
            "    $s.SetOutputToDefaultAudioDevice(); "
            "    $s.Speak($line.Substring(6)) "
            "  }; "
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
            if proc.stdout is not None:
                proc.stdout.readline()
            self._win_worker = proc
            return proc
        except Exception as exc:
            logger.warning("Failed to start persistent Windows TTS worker: %s", exc)
            self._win_worker = None
            return None

    def _synthesize_wav(self, text: str, wav_path: Path) -> bool:
        """Render speech silently into `wav_path` for playback to a specific audio device."""
        sys_name = platform.system()
        if sys_name == "Windows":
            with self._lock:
                proc = self._ensure_win_worker_unlocked()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return False
            safe_text = text.replace("|", " ").replace("\n", " ")
            proc.stdin.write(f"WAV|{wav_path}|{safe_text}\n")
            proc.stdin.flush()
            proc.stdout.readline()
            return wav_path.exists() and wav_path.stat().st_size > 44

        if sys_name == "Darwin":
            say_bin = shutil.which("say")
            if not say_bin:
                return False
            wpm = max(130, min(340, 210 + self.rate * 20))
            cmd = [say_bin, "-r", str(wpm), "-o", str(wav_path), "--data-format=LEI16@22050"]
            if self.voice_name:
                cmd.extend(["-v", self.voice_name])
            cmd.append(text)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return wav_path.exists()

        for candidate in ("espeak-ng", "espeak"):
            bin_path = shutil.which(candidate)
            if bin_path:
                wpm = max(120, min(320, 185 + self.rate * 18))
                subprocess.run(
                    [bin_path, "-s", str(wpm), "-w", str(wav_path), text],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return wav_path.exists()
        return False

    @staticmethod
    def _play_wav_on_device(wav_path: Path, device_idx: int) -> None:
        import sounddevice as sd

        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            rate = wf.getframerate()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            audio = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        if channels > 1:
            audio = audio.reshape(-1, channels)
        sd.play(audio, samplerate=rate, device=device_idx, blocking=True)

    def speak(self, text: str, blocking: bool = True) -> bool:
        """Speak text into the configured Discord voice output device (or default speakers)."""
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return False
        payload = cleaned[:1000]
        target = find_discord_output_device(self.output_device)

        def _run() -> None:
            with self._speak_lock:
                self._set_speaking(True)
                try:
                    # Prefer direct WAV -> chosen/virtual-cable output device (e.g. VB-Cable for Discord)
                    if target is not None:
                        dev_idx, dev_name = target
                        fd, tmp = tempfile.mkstemp(prefix="stratos-tts-", suffix=".wav")
                        os.close(fd)
                        wav_path = Path(tmp)
                        try:
                            if self._synthesize_wav(payload, wav_path):
                                logger.info("Playing TTS to audio device '%s' (id=%d)", dev_name, dev_idx)
                                self._play_wav_on_device(wav_path, dev_idx)
                                return
                        finally:
                            try:
                                wav_path.unlink(missing_ok=True)
                            except Exception:
                                pass

                    # Fallback: default OS playback
                    if platform.system() == "Windows":
                        with self._lock:
                            proc = self._ensure_win_worker_unlocked()
                        if proc is None or proc.stdin is None or proc.stdout is None:
                            return
                        proc.stdin.write(f"SPEAK|{payload.replace('|', ' ')}\n")
                        proc.stdin.flush()
                        proc.stdout.readline()
                        return

                    cmd = self._build_unix_cmd(payload)
                    if cmd is None:
                        return
                    with self._lock:
                        proc = subprocess.Popen(
                            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                        )
                        self._proc = proc
                    proc.wait()
                except Exception as exc:
                    logger.warning("TTS speech failed: %s", exc)
                    self._kill_win_worker()
                finally:
                    with self._lock:
                        self._proc = None
                    self._set_speaking(False)

        if blocking:
            _run()
        else:
            threading.Thread(target=_run, daemon=True, name="stratos-tts").start()
        return True

    def _build_unix_cmd(self, text: str) -> list[str] | None:
        if platform.system() == "Darwin":
            say_bin = shutil.which("say")
            if not say_bin:
                return None
            wpm = max(130, min(340, 210 + self.rate * 20))
            cmd = [say_bin, "-r", str(wpm)]
            if self.voice_name:
                cmd.extend(["-v", self.voice_name])
            cmd.append(text)
            return cmd
        for candidate in ("espeak-ng", "espeak", "spd-say"):
            bin_path = shutil.which(candidate)
            if bin_path:
                if candidate == "spd-say":
                    return [bin_path, "--wait", text]
                wpm = max(120, min(320, 185 + self.rate * 18))
                return [bin_path, "-s", str(wpm), text]
        return None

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
        """Immediately stop any active speech or virtual-cable playback."""
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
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
