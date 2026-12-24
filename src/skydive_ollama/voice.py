"""Local offline voice input powered by faster-whisper and sounddevice with energy VAD."""

from __future__ import annotations

import logging
import queue
import re
import threading
from collections.abc import Callable

import numpy as np

from .config import VoiceConfig

logger = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_transcript(text: str) -> str:
    return _PUNCT_RE.sub("", text).strip().lower()


def is_stop_phrase(text: str, stop_phrases: list[str]) -> bool:
    """Return True if a spoken utterance matches a configured immediate-stop phrase."""
    norm = normalize_transcript(text)
    if not norm:
        return False
    return any(norm == normalize_transcript(p) for p in stop_phrases if p.strip())


def extract_wake_command(text: str, wake_words: list[str]) -> str | None:
    """If `text` includes a wake word (e.g. 'Hey Stratos'), return the trailing command, else None."""
    lowered = text.lower()
    for ww in sorted(wake_words, key=len, reverse=True):
        w = ww.strip().lower()
        if not w:
            continue
        m = re.search(rf"\b{re.escape(w)}\b[\s,.:;!?-]*", lowered)
        if m:
            cmd = text[m.end() :].strip()
            return cmd or None
    return None


def voice_dependencies_available() -> tuple[bool, str]:
    """Check whether optional offline voice dependencies (`sounddevice` + `faster-whisper`) exist."""
    missing: list[str] = []
    try:
        import sounddevice  # noqa: F401
    except Exception:
        missing.append("sounddevice")
    try:
        import faster_whisper  # noqa: F401
    except Exception:
        missing.append("faster-whisper")
    if missing:
        return False, f"Missing optional voice packages: {', '.join(missing)}. Install with `pip install -e '.[voice]'`."
    return True, "Local Whisper voice dependencies ready."


class SpeechSegmenter:
    """Energy-based Voice Activity Detector that yields complete float32 speech segments."""

    def __init__(
        self,
        sample_rate: int = 16000,
        rms_threshold: float = 0.018,
        silence_duration_s: float = 1.05,
        min_speech_duration_s: float = 0.35,
        max_speech_duration_s: float = 25.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.rms_threshold = rms_threshold
        self.silence_duration_s = silence_duration_s
        self.min_speech_duration_s = min_speech_duration_s
        self.max_speech_duration_s = max_speech_duration_s

        self._speaking = False
        self._chunks: list[np.ndarray] = []
        self._speech_samples = 0
        self._silence_samples = 0

    def reset(self) -> None:
        self._speaking = False
        self._chunks.clear()
        self._speech_samples = 0
        self._silence_samples = 0

    def feed(self, chunk: np.ndarray) -> tuple[float, np.ndarray | None]:
        """Feed a 1-D float32 audio chunk. Returns (normalized_rms_level, completed_segment_or_None)."""
        mono = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return 0.0, None

        rms = float(np.sqrt(np.mean(mono * mono)))
        level = min(1.0, rms / max(self.rms_threshold * 4.0, 1e-5))
        is_voiced = rms >= self.rms_threshold

        if is_voiced:
            self._speaking = True
            self._chunks.append(mono)
            self._speech_samples += mono.size
            self._silence_samples = 0
            if (self._speech_samples / self.sample_rate) >= self.max_speech_duration_s:
                return level, self._flush()
            return level, None

        if self._speaking:
            self._chunks.append(mono)
            self._silence_samples += mono.size
            if (self._silence_samples / self.sample_rate) >= self.silence_duration_s:
                return level, self._flush()

        return level, None

    def _flush(self) -> np.ndarray | None:
        speech_s = self._speech_samples / float(self.sample_rate)
        if not self._chunks or speech_s < self.min_speech_duration_s:
            self.reset()
            return None
        audio = np.concatenate(self._chunks).astype(np.float32)
        self.reset()
        return audio


class LocalVoiceListener:
    """Continuously listens on the local microphone and transcribes speech offline via faster-whisper."""

    def __init__(
        self,
        config: VoiceConfig,
        on_transcript: Callable[[str], None],
        on_stop_phrase: Callable[[], None],
        on_audio_level: Callable[[float], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.on_transcript = on_transcript
        self.on_stop_phrase = on_stop_phrase
        self.on_audio_level = on_audio_level or (lambda _lvl: None)
        self.on_status = on_status or (lambda _msg: None)

        self._muted = config.start_muted or not config.enabled
        self._suppressed = False
        self._stop_event = threading.Event()
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._worker: threading.Thread | None = None
        self._stream = None
        self._whisper_model = None
        self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self.on_audio_level(0.0)

    def set_suppressed(self, suppressed: bool) -> None:
        """Temporarily suppress mic pickup while STRATOS is speaking aloud."""
        self._suppressed = suppressed
        if suppressed:
            self.on_audio_level(0.0)

    def toggle_mute(self) -> bool:
        self.set_muted(not self._muted)
        return self._muted

    def start(self) -> tuple[bool, str]:
        if not self.config.enabled:
            self._available = False
            return False, "Voice disabled in settings."

        ok, msg = voice_dependencies_available()
        if not ok:
            self._available = False
            return False, msg

        try:
            import sounddevice as sd

            blocksize = int(self.config.sample_rate * 0.05)  # 50ms chunks for fast end-of-speech

            def audio_callback(indata, _frames, _time_info, status) -> None:
                if status:
                    logger.debug("Audio input status: %s", status)
                if self._muted or self._suppressed or self._stop_event.is_set():
                    return
                try:
                    self._audio_queue.put_nowait(indata[:, 0].copy())
                except queue.Full:
                    pass

            device_arg: int | None = self.config.input_device
            if device_arg is None and (
                self.config.input_device_name or self.config.discord_call_mode
            ):
                from .tts import find_call_input_device

                found = find_call_input_device(self.config.input_device_name)
                if found is not None:
                    device_arg = found[0]
                    logger.info("Voice listener using input device '%s' (id=%d)", found[1], found[0])

            self._stop_event.clear()
            self._stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                device=device_arg,
                callback=audio_callback,
            )
            self._stream.start()
        except Exception as exc:
            self._available = False
            return False, f"Microphone unavailable: {exc}"

        self._available = True
        self._worker = threading.Thread(
            target=self._transcribe_loop,
            name="skydive-whisper-worker",
            daemon=True,
        )
        self._worker.start()
        return True, f"Local Whisper ({self.config.whisper_model}) ready."

    def stop(self) -> None:
        self._stop_event.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.on_audio_level(0.0)

    def _ensure_model(self):
        if self._whisper_model is None:
            from faster_whisper import WhisperModel

            self.on_status(f"Loading local Whisper ({self.config.whisper_model})...")
            self._whisper_model = WhisperModel(
                self.config.whisper_model,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )
            self.on_status("Listening")
        return self._whisper_model

    def _transcribe_loop(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=self.config.sample_rate,
            rms_threshold=self.config.vad_rms_threshold,
            silence_duration_s=self.config.silence_duration_s,
            min_speech_duration_s=self.config.min_speech_duration_s,
        )

        if self.config.preload_model:
            try:
                self._ensure_model()
            except Exception as exc:
                logger.warning("Whisper preload failed (will retry on speech): %s", exc)

        while not self._stop_event.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                if self._muted or self._suppressed:
                    segmenter.reset()
                continue

            if self._muted or self._suppressed:
                segmenter.reset()
                self.on_audio_level(0.0)
                continue

            level, segment = segmenter.feed(chunk)
            self.on_audio_level(level)

            if segment is None:
                continue

            try:
                model = self._ensure_model()
                # SpeechSegmenter already trimmed silence; skip redundant Silero VAD & timestamps.
                segments, _info = model.transcribe(
                    segment,
                    beam_size=1,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    without_timestamps=True,
                )
                text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
                if not text:
                    continue
                if is_stop_phrase(text, self.config.stop_phrases):
                    self.on_stop_phrase()
                else:
                    if self.config.wake_word_enabled and not self.config.discord_call_mode:
                        cmd = extract_wake_command(text, self.config.wake_words)
                        if not cmd:
                            continue
                        text = cmd
                    self.on_transcript(text)
            except Exception as exc:
                logger.warning("Local Whisper transcription error: %s", exc)
                self.on_status(f"Voice error: {exc}")
