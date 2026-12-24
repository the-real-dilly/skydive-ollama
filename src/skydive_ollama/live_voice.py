"""Full-duplex Gemini Live WebSocket session: real-time voice + screen + tool execution with barge-in."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from typing import Any

import numpy as np

from .capture import ScreenCapturer
from .config import SkydiveConfig
from .executor import DesktopExecutor
from .models import ActionSpec, AgentDecision
from .safety import evaluate_action_safety
from .tts import find_call_input_device, find_discord_output_device

logger = logging.getLogger(__name__)

_LIVE_WS_BASE = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.BidiGenerateContent"
)

_LIVE_TOOL_DECL = [
    {
        "functionDeclarations": [
            {
                "name": "desktop_action",
                "description": (
                    "Execute a STRATOS desktop action on the live screen "
                    "(click, type_text, press_key, scroll, open_app, open_url, copy, paste, generate_image)."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "type": {"type": "STRING"},
                        "x": {"type": "INTEGER"},
                        "y": {"type": "INTEGER"},
                        "text": {"type": "STRING"},
                        "url": {"type": "STRING"},
                        "press_enter": {"type": "BOOLEAN"},
                        "keys": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "dx": {"type": "INTEGER"},
                        "dy": {"type": "INTEGER"},
                    },
                    "required": ["type"],
                },
            }
        ]
    }
]


class LiveVoiceSession:
    """Streams 16kHz mic audio + live screen frames to Gemini Live and plays 24kHz voice back with barge-in."""

    def __init__(
        self,
        config: SkydiveConfig,
        model: str = "models/gemini-2.5-flash-native-audio-preview-12-2025",
        api_key: str = "",
        voice_name: str = "Aoede",
    ) -> None:
        self.config = config
        self.model = model if model.startswith("models/") else f"models/{model}"
        self.api_key = (
            api_key.strip()
            or config.http_api.api_key.strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )
        self.voice_name = voice_name
        self.capturer = ScreenCapturer()
        self.executor = DesktopExecutor()
        self._running = False
        self._model_speaking = False

    def _dispatch_tool(self, args: dict[str, Any]) -> str:
        try:
            action = ActionSpec.model_validate(args)
            dec = AgentDecision(status="Live action", action=action)
            verdict = evaluate_action_safety(dec, self.config.mode, self.config.safety)
            if not verdict.allowed:
                return f"Blocked: {verdict.reason}"
            if verdict.requires_confirmation:
                return f"Needs approval (switch to --mode cyco for full autonomy): {verdict.reason}"
            monitors = self.capturer.list_monitors()
            mon = monitors[0] if monitors else self.capturer.capture().monitor
            out, _ = self.executor.execute(action, mon, self.config.speed_profile())
            return out
        except Exception as exc:
            return f"Action error: {exc}"

    async def run_async(self) -> int:
        if not self.api_key:
            print("Set GEMINI_API_KEY (or GOOGLE_API_KEY) to use --live-voice.")
            return 1
        try:
            import websockets
        except ImportError:
            print("Install websockets first: pip install websockets")
            return 1
        try:
            import sounddevice as sd
        except ImportError:
            print("Install sounddevice first: pip install sounddevice")
            return 1

        url = f"{_LIVE_WS_BASE}?key={self.api_key}"
        in_dev = find_call_input_device(self.config.voice.input_device_name) if self.config.voice.discord_call_mode else None
        out_dev = find_discord_output_device(self.config.voice.tts_output_device)
        in_idx = in_dev[0] if in_dev else self.config.voice.input_device
        out_idx = out_dev[0] if out_dev else None

        print(f"Connecting to Gemini Live ({self.model}, voice={self.voice_name})...")
        print("Talk naturally — interrupt anytime (barge-in). Press Ctrl+C to exit.")

        self._running = True
        audio_in_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=40)
        loop = asyncio.get_running_loop()

        def _mic_cb(indata, _frames, _t, _status) -> None:
            if not self._running:
                return
            pcm16 = (np.clip(indata[:, 0], -1.0, 1.0) * 32767.0).astype(np.int16)
            rms = float(np.sqrt(np.mean(indata[:, 0] ** 2)))
            # Instant barge-in: user started speaking -> stop playback immediately!
            if self._model_speaking and rms > max(0.03, self.config.voice.vad_rms_threshold * 1.8):
                self._model_speaking = False
                try:
                    sd.stop()
                except Exception:
                    pass
            try:
                loop.call_soon_threadsafe(audio_in_q.put_nowait, pcm16.tobytes())
            except Exception:
                pass

        async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
            setup_msg = {
                "setup": {
                    "model": self.model,
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {"voiceName": self.voice_name}
                            }
                        },
                    },
                    "systemInstruction": {
                        "parts": [
                            {
                                "text": (
                                    "You are STRATOS, a fast, smooth, natural real-time voice & desktop "
                                    "assistant. Keep spoken answers concise and conversational (1-2 sentences). "
                                    "Use desktop_action whenever asked to click, type, open apps, or control the PC."
                                )
                            }
                        ]
                    },
                    "tools": _LIVE_TOOL_DECL,
                }
            }
            await ws.send(json.dumps(setup_msg))
            await ws.recv()  # setupComplete
            print("Live voice session connected!")

            stream = sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="float32",
                blocksize=1600,  # 100ms
                device=in_idx,
                callback=_mic_cb,
            )
            stream.start()

            async def _send_audio() -> None:
                while self._running:
                    chunk = await audio_in_q.get()
                    await ws.send(
                        json.dumps(
                            {
                                "realtimeInput": {
                                    "mediaChunks": [
                                        {
                                            "mimeType": "audio/pcm;rate=16000",
                                            "data": base64.b64encode(chunk).decode("ascii"),
                                        }
                                    ]
                                }
                            }
                        )
                    )

            async def _send_screen() -> None:
                while self._running:
                    await asyncio.sleep(2.5)
                    try:
                        frame = self.capturer.capture(
                            monitor_index=self.config.monitor_index,
                            max_width=960,
                            show_grid=self.config.show_coordinate_grid,
                            jpeg_quality=65,
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "realtimeInput": {
                                        "mediaChunks": [
                                            {"mimeType": "image/jpeg", "data": frame.base64_jpeg}
                                        ]
                                    }
                                }
                            )
                        )
                    except Exception:
                        pass

            async def _recv_loop() -> None:
                async for raw in ws:
                    data = json.loads(raw)
                    sc = data.get("serverContent") or {}
                    mt = sc.get("modelTurn") or {}
                    for part in mt.get("parts") or []:
                        inline = part.get("inlineData") or {}
                        if inline.get("data") and "audio" in str(inline.get("mimeType", "")):
                            pcm = np.frombuffer(
                                base64.b64decode(inline["data"]), dtype=np.int16
                            ).astype(np.float32) / 32768.0
                            self._model_speaking = True
                            sd.play(pcm, samplerate=24000, device=out_idx, blocking=False)
                        if part.get("text"):
                            print(f"[STRATOS]: {part['text']}")
                    if sc.get("turnComplete"):
                        self._model_speaking = False

                    tc = data.get("toolCall") or {}
                    responses = []
                    for fc in tc.get("functionCalls") or []:
                        if fc.get("name") == "desktop_action":
                            res_txt = self._dispatch_tool(fc.get("args") or {})
                            print(f"[Live Action]: {res_txt}")
                            responses.append(
                                {
                                    "id": fc.get("id"),
                                    "name": "desktop_action",
                                    "response": {"result": res_txt},
                                }
                            )
                    if responses:
                        await ws.send(json.dumps({"toolResponse": {"functionResponses": responses}}))

            try:
                await asyncio.gather(_send_audio(), _send_screen(), _recv_loop())
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass
            finally:
                self._running = False
                stream.stop()
                stream.close()
                sd.stop()
        return 0

    def run(self) -> int:
        try:
            return asyncio.run(self.run_async())
        except KeyboardInterrupt:
            return 0
