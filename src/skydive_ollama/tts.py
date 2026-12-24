"""Neural (Edge-TTS) & native Text-to-Speech engine with direct Discord voice audio routing."""

from __future__ import annotations

import asyncio
import io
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

NEURAL_VOICE_PRESETS: list[tuple[str, str]] = [
    ("en-US-AvaMultilingualNeural", "Ava — Smooth & alluring (Edge Neural, default)"),
    ("en-US-EmmaMultilingualNeural", "Emma — Warm & velvety (Edge Neural)"),
    ("en-GB-SoniaNeural", "Sonia — Sultry British (Edge Neural)"),
    ("en-US-JennyNeural", "Jenny — Soft & natural (Edge Neural)"),
    ("en-US-AndrewMultilingualNeural", "Andrew — Deep & smooth (Edge Neural)"),
    ("en-GB-RyanNeural", "Ryan — Smooth British (Edge Neural)"),
    ("en-US-BrianMultilingualNeural", "Brian — Warm baritone (Edge Neural)"),
    ("21m00Tcm4TlvDq8ikWAM", "Rachel — Studio warm (ElevenLabs)"),
    ("EXAVITQu4vr4xnSDxMaL", "Bella — Soft & sultry (ElevenLabs)"),
    ("XB0fDUnXU5powFXDhCwa", "Charlotte — Smooth & seductive (ElevenLabs)"),
    ("TxGEqnHWrfWFTfGW9XjX", "Josh — Deep & smooth (ElevenLabs)"),
    ("af_bella", "Bella — Local offline neural (Kokoro)"),
    ("af_heart", "Heart — Warm local neural (Kokoro)"),
    ("bf_emma", "Emma — British local neural (Kokoro)"),
    ("", "System Offline Voice (Windows SAPI / macOS say)"),
]

_VIRTUAL_CABLE_HINTS = (
    "cable input",
    "vb-audio virtual cable",
    "voicemeeter input",
    "voicemeeter aux input",
    "blackhole",
    "virtual audio",
)

_CALL_INPUT_HINTS = (
    "stereo mix",
    "what u hear",
    "cable output",
    "voicemeeter out",
    "voicemeeter aux out",
    "blackhole",
    "loopback",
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


def list_input_devices() -> list[tuple[int, str]]:
    """Return available audio recording / loopback input devices as (device_index, name)."""
    try:
        import sounddevice as sd

        out: list[tuple[int, str]] = []
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0:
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


def find_call_input_device(preferred: str = "") -> tuple[int, str] | None:
    """Resolve an audio input/loopback device for hearing Discord voice calls."""
    devices = list_input_devices()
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
        if any(hint in low for hint in _CALL_INPUT_HINTS):
            return idx, name
    return None


def _decode_mp3_to_pcm(mp3_bytes: bytes) -> tuple[np.ndarray, int] | None:
    """Decode MP3 bytes to (float32_audio, sample_rate) using PyAV (bundled with faster-whisper)."""
    try:
        import av

        container = av.open(io.BytesIO(mp3_bytes))
        stream = container.streams.audio[0]
        sr = int(stream.rate or 24000)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()
                chunks.append(arr.reshape(-1))
        container.close()
        if not chunks:
            return None
        return np.concatenate(chunks).astype(np.float32), sr
    except Exception as exc:
        logger.debug("PyAV MP3 decode unavailable: %s", exc)
        return None


class SpeechEngine:
    """Neural (Edge-TTS) + native OS TTS with direct routing into Discord voice."""

    def __init__(
        self,
        rate: int = 2,
        voice_name: str = "en-US-AvaMultilingualNeural",
        pitch: str = "-3Hz",
        output_device: str = "",
        provider: str = "edge",
        elevenlabs_api_key: str = "",
        on_speaking_changed: Callable[[bool], None] | None = None,
    ) -> None:
        self.rate = max(-5, min(5, int(rate)))
        self.voice_name = voice_name.strip()
        self.pitch = pitch.strip() or "-3Hz"
        self.output_device = output_device.strip()
        self.provider = provider.strip().lower() or "edge"
        self.elevenlabs_api_key = elevenlabs_api_key.strip()
        self._on_speaking_changed = on_speaking_changed
        self._lock = threading.Lock()
        self._speak_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._win_worker: subprocess.Popen[str] | None = None
        self._kokoro_pipe: object | None = None
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def warmup(self) -> None:
        """Pre-start the persistent Windows PowerShell SAPI fallback worker."""
        if platform.system() == "Windows":
            with self._lock:
                self._ensure_win_worker_unlocked()

    def _synthesize_elevenlabs(self, text: str) -> tuple[np.ndarray, int] | None:
        """Synthesize ultra-realistic speech via ElevenLabs REST API and decode MP3 to PCM."""
        api_key = self.elevenlabs_api_key or os.environ.get("ELEVENLABS_API_KEY", "").strip()
        if not api_key:
            return None
        voice_id = self.voice_name
        if not voice_id or "Neural" in voice_id or "_" in voice_id:
            voice_id = "EXAVITQu4vr4xnSDxMaL"  # Bella default
        try:
            import httpx

            resp = httpx.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={
                    "xi-api-key": api_key,
                    "Accept": "audio/mpeg",
                    "Content-Type": "application/json",
                },
                json={
                    "text": text,
                    "model_id": "eleven_turbo_v2_5",
                    "voice_settings": {"stability": 0.45, "similarity_boost": 0.78},
                },
                timeout=20.0,
            )
            if resp.status_code != 200 or not resp.content:
                logger.debug("ElevenLabs TTS returned %d", resp.status_code)
                return None
            return _decode_mp3_to_pcm(resp.content)
        except Exception as exc:
            logger.debug("ElevenLabs TTS failed (falling back): %s", exc)
            return None

    def _synthesize_kokoro(self, text: str) -> tuple[np.ndarray, int] | None:
        """Synthesize zero-network-lag local neural speech via Kokoro if installed."""
        voice = self.voice_name if "_" in self.voice_name else "af_bella"
        try:
            from kokoro import KPipeline  # type: ignore[import-not-found]

            if self._kokoro_pipe is None:
                lang = "b" if voice.startswith("b") else "a"
                self._kokoro_pipe = KPipeline(lang_code=lang)
            chunks = [audio for _gs, _ps, audio in self._kokoro_pipe(text, voice=voice, speed=1.05)]
            if not chunks:
                return None
            arr = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks])
            return arr, 24000
        except Exception as exc:
            logger.debug("Local Kokoro TTS unavailable: %s", exc)
            return None

    def _synthesize_neural(self, text: str) -> tuple[np.ndarray, int] | None:
        """Synthesize neural speech using ElevenLabs, local Kokoro, or free Edge-TTS."""
        if self.provider == "system":
            return None
        if self.provider == "elevenlabs" or (
            self.voice_name
            and "Neural" not in self.voice_name
            and "_" not in self.voice_name
            and len(self.voice_name) >= 16
        ):
            pcm = self._synthesize_elevenlabs(text)
            if pcm is not None:
                return pcm
        if self.provider == "kokoro" or "_" in self.voice_name:
            pcm = self._synthesize_kokoro(text)
            if pcm is not None:
                return pcm

        voice = self.voice_name if (self.voice_name and "Neural" in self.voice_name) else "en-US-AvaMultilingualNeural"
        try:
            import edge_tts
        except ImportError:
            return None

        pct = max(-35, min(35, self.rate * 5))
        rate_str = f"{pct:+d}%"

        async def _fetch() -> bytes:
            comm = edge_tts.Communicate(
                text, voice=voice, rate=rate_str, pitch=self.pitch
            )
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        try:
            mp3_bytes = asyncio.run(_fetch())
            if not mp3_bytes:
                return None
            return _decode_mp3_to_pcm(mp3_bytes)
        except Exception as exc:
            logger.debug("Edge-TTS synthesis failed (falling back to OS TTS): %s", exc)
            return None

    def _ensure_win_worker_unlocked(self) -> subprocess.Popen[str] | None:
        if self._win_worker is not None and self._win_worker.poll() is None:
            return self._win_worker
        env = dict(os.environ)
        env["STRATOS_TTS_VOICE"] = "" if "Neural" in self.voice_name else self.voice_name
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
        """Render OS speech silently into `wav_path` for playback to a specific audio device."""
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
            if self.voice_name and "Neural" not in self.voice_name:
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
    def _play_pcm(audio: np.ndarray, sample_rate: int, device_idx: int | None) -> None:
        import sounddevice as sd

        sd.play(audio, samplerate=sample_rate, device=device_idx, blocking=True)

    @staticmethod
    def _play_wav_on_device(wav_path: Path, device_idx: int | None) -> None:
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
        SpeechEngine._play_pcm(audio, rate, device_idx)

    def speak(self, text: str, blocking: bool = True) -> bool:
        """Speak text using neural Edge-TTS (or OS fallback) routed to Discord voice / speakers."""
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return False
        payload = cleaned[:1000]
        target = find_discord_output_device(self.output_device)
        dev_idx = target[0] if target is not None else None

        def _run() -> None:
            with self._speak_lock:
                self._set_speaking(True)
                try:
                    # 1. Preferred: smooth neural Edge-TTS -> sounddevice (routes to VB-Cable or default)
                    pcm = self._synthesize_neural(payload)
                    if pcm is not None:
                        audio, sr = pcm
                        self._play_pcm(audio, sr, dev_idx)
                        return

                    # 2. OS TTS rendered to WAV -> specific virtual cable output
                    if dev_idx is not None:
                        fd, tmp = tempfile.mkstemp(prefix="stratos-tts-", suffix=".wav")
                        os.close(fd)
                        wav_path = Path(tmp)
                        try:
                            if self._synthesize_wav(payload, wav_path):
                                self._play_wav_on_device(wav_path, dev_idx)
                                return
                        finally:
                            try:
                                wav_path.unlink(missing_ok=True)
                            except Exception:
                                pass

                    # 3. Fallback: OS default speaker playback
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
            if self.voice_name and "Neural" not in self.voice_name:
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
