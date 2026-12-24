"""Universal Coding CLI adapter supporting OpenAI Codex, Devin/Devin-Fed, Gemini, Anthropic Claude Code, and custom CLIs."""

from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import CLI_PROVIDER_DEFAULTS, CliTransport, DevinFedConfig, ProviderType
from .devin_client import (
    _extract_latest_turn,
    parse_devin_models_output,
    resolve_devin_binary,
    strip_ansi,
)
from .models import AgentDecision, decision_json_schema, parse_agent_decision
from .providers import ProviderError, ProviderModelInfo

logger = logging.getLogger(__name__)


class CodingCliError(ProviderError):
    """Raised when an external coding CLI backend fails or is unavailable."""


def resolve_cli_binary(binary: str, provider: str) -> str | None:
    """Resolve a coding CLI executable (codex, claude, gemini, devin, devin-fed, or custom path)."""
    default_bin = CLI_PROVIDER_DEFAULTS.get(provider, {}).get("binary", "")
    candidate = binary.strip() or default_bin
    if not candidate:
        return None

    found = resolve_devin_binary(candidate)
    if found:
        return found

    # Additional npm / nvm / volta / brew global bin locations common for codex, claude, gemini CLIs.
    home = Path.home()
    extra_dirs = [
        home / ".npm-global" / "bin",
        home / ".volta" / "bin",
        home / ".pnpm",
        home / ".bun" / "bin",
        home / ".cargo" / "bin",
    ]
    if os.name == "nt":
        appdata = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
        extra_dirs.append(appdata / "npm")

    names = [candidate]
    if os.name == "nt" and not candidate.lower().endswith((".exe", ".cmd", ".bat")):
        names.extend([f"{candidate}.cmd", f"{candidate}.exe"])

    for d in extra_dirs:
        for name in names:
            p = d / name
            if p.is_file():
                return str(p)
    return None


def _unwrap_cli_json_envelope(raw_text: str) -> str:
    """Unwrap JSON envelopes emitted by `claude -p --output-format json` or `gemini -p --output-format json`."""
    cleaned = strip_ansi(raw_text).strip()
    if not cleaned:
        return ""
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return cleaned

    if isinstance(obj, dict):
        # Already an AgentDecision directly
        if "action" in obj and isinstance(obj["action"], dict):
            return cleaned
        # Claude Code: {"type":"result","result":"..."} ; Gemini CLI: {"response":"..."}
        for key in ("result", "response", "output", "text", "content"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return cleaned


class CodingCliClient:
    """Unified VisionProvider bridging STRATOS to OpenAI, Devin/Devin-Fed, Gemini, Anthropic, or custom CLIs."""

    def __init__(
        self,
        provider: ProviderType,
        binary: str = "",
        transport: CliTransport = "auto",
        default_model: str = "",
        config_path: str = "",
        acp_args: list[str] | None = None,
        extra_args: list[str] | None = None,
        timeout_s: float = 90.0,
    ) -> None:
        self.provider = provider
        defaults = CLI_PROVIDER_DEFAULTS.get(provider, {})
        self.label = defaults.get("label", provider)
        self.binary = binary.strip() or defaults.get("binary", "")
        raw_transport = transport if transport != "auto" else defaults.get("transport", "headless")
        self.transport: str = "acp" if raw_transport == "acp" else "headless"
        self.default_model = default_model.strip()
        self.config_path = config_path.strip()
        self.acp_args = list(acp_args or [])
        self.extra_args = list(extra_args or [])
        self.timeout_s = timeout_s

        self._scratch_dir = Path(tempfile.mkdtemp(prefix=f"stratos-{provider}-"))
        self._lock = threading.Lock()

        # Persistent ACP state (used by devin, devin-fed, gemini --acp, or custom ACP agents)
        self._acp_proc: subprocess.Popen[str] | None = None
        self._acp_model: str = ""
        self._acp_session_id: str | None = None
        self._acp_req_id: int = 0
        self._acp_initialized: bool = False
        self._acp_system_sent: bool = False
        self._acp_supports_image: bool = True
        self._acp_turn_count: int = 0
        self.acp_rollover_turns: int = 20

        # Active headless subprocess handle for instant cancellation
        self._headless_proc: subprocess.Popen[str] | None = None

    def _effective_binary(self) -> str:
        resolved = resolve_cli_binary(self.binary, self.provider)
        if not resolved:
            hint = CLI_PROVIDER_DEFAULTS.get(self.provider, {}).get("auth_hint", "")
            raise CodingCliError(
                f"Cannot find {self.label} binary ('{self.binary or self.provider}') on PATH. "
                f"Install it or set the binary path in Settings. {hint}".strip()
            )
        return resolved

    def _effective_devin_config(self) -> str | None:
        if self.config_path:
            return str(Path(self.config_path).expanduser())
        if self.provider == "devin-fed":
            default_fed = DevinFedConfig.default_fed_config_path()
            if default_fed.is_file():
                return str(default_fed)
        return None

    def health_check(self) -> tuple[bool, str]:
        """Verify CLI binary exists, check version, and run auth status when supported."""
        resolved = resolve_cli_binary(self.binary, self.provider)
        if not resolved:
            hint = CLI_PROVIDER_DEFAULTS.get(self.provider, {}).get("auth_hint", "")
            return (
                False,
                f"{self.label} ('{self.binary or self.provider}') not found on PATH. {hint}".strip(),
            )

        version_str = ""
        try:
            ver = subprocess.run(
                [resolved, "--version"],
                capture_output=True,
                text=True,
                timeout=8.0,
                check=False,
            )
            out = strip_ansi((ver.stdout or ver.stderr or "").strip())
            if out:
                version_str = out.splitlines()[0]
        except Exception as exc:
            return False, f"Failed to run {resolved} --version: {exc}"

        auth_note = ""
        if self.provider in ("devin", "devin-fed"):
            try:
                auth = subprocess.run(
                    [resolved, "auth", "status"],
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                auth_text = strip_ansi((auth.stdout or auth.stderr or "").strip())
                if auth.returncode != 0:
                    return (
                        False,
                        f"Found {version_str or resolved}, but not signed in. Run `{self.binary} auth login`. ({auth_text[:160]})",
                    )
                if auth_text:
                    auth_note = f" — {auth_text.splitlines()[0]}"
            except Exception:
                pass

        label = version_str or resolved
        return True, f"Connected to {self.label}: {label} ({self.transport.upper()} mode){auth_note}"

    def list_models(self) -> list[ProviderModelInfo]:
        """Return dynamically discovered models (Devin) or curated presets for OpenAI/Gemini/Anthropic."""
        if self.provider in ("devin", "devin-fed"):
            resolved = self._effective_binary()
            try:
                proc = subprocess.run(
                    [resolved, "models", "list", "--format", "json"],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
            except Exception as exc:
                raise CodingCliError(f"Failed to list models from {self.binary}: {exc}") from exc
            if proc.returncode != 0:
                err = strip_ansi((proc.stderr or proc.stdout or "").strip())
                raise CodingCliError(f"`{self.binary} models list` failed: {err[:220]}")
            return parse_devin_models_output(proc.stdout)

        presets: dict[str, list[tuple[str, str]]] = {
            "openai": [
                ("", "Codex default model (from your Codex CLI config)"),
                ("gpt-5.4", "OpenAI GPT-5.4 (recommended for vision & computer use)"),
                ("gpt-5.3-codex", "OpenAI GPT-5.3 Codex"),
                ("o3", "OpenAI o3 reasoning"),
            ],
            "gemini": [
                ("", "Gemini CLI default model (recommended)"),
                ("gemini-3.5-flash-lite", "Google Gemini 3.5 Flash-Lite (fast real-time loop)"),
                ("gemini-3-pro", "Google Gemini 3 Pro (high-accuracy long tasks)"),
                ("gemini-2.5-pro", "Google Gemini 2.5 Pro"),
            ],
            "anthropic": [
                ("", "Claude Code default model"),
                ("sonnet", "Anthropic Claude Sonnet (balanced speed & vision)"),
                ("opus", "Anthropic Claude Opus (highest reasoning accuracy)"),
                ("haiku", "Anthropic Claude Haiku (fastest low-latency steps)"),
            ],
        }
        return [
            ProviderModelInfo(name=name, display_label=label, is_vision=True)
            for name, label in presets.get(self.provider, [("", "CLI default model")])
        ]

    def chat_decision(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
    ) -> AgentDecision:
        del temperature
        chosen_model = (model or self.default_model).strip()
        if self.transport == "acp":
            return self._chat_via_acp(chosen_model, messages)
        return self._chat_via_headless(chosen_model, messages)

    def reset_session(self) -> None:
        with self._lock:
            self._acp_session_id = None
            self._acp_system_sent = False

    def cancel(self) -> None:
        proc_h = self._headless_proc
        if proc_h is not None and proc_h.poll() is None:
            try:
                proc_h.terminate()
            except Exception:
                pass

        acp = self._acp_proc
        session_id = self._acp_session_id
        if acp is not None and acp.poll() is None and session_id and acp.stdin:
            try:
                cancel_msg = {
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": {"sessionId": session_id},
                }
                acp.stdin.write(json.dumps(cancel_msg) + "\n")
                acp.stdin.flush()
            except Exception:
                pass

    def close(self) -> None:
        self.cancel()
        with self._lock:
            self._stop_acp_unlocked()
        shutil.rmtree(self._scratch_dir, ignore_errors=True)

    def __enter__(self) -> CodingCliClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Transport A: Agent Client Protocol (ACP) JSON-RPC 2.0 over stdio
    # ------------------------------------------------------------------

    def _acp_launch_cmd(self, resolved: str, model: str) -> list[str]:
        if self.acp_args:
            cmd = [resolved, *self.acp_args]
            if model:
                cmd.extend(["--model", model])
            return cmd + self.extra_args

        if self.provider in ("devin", "devin-fed"):
            cmd = [resolved, "acp"]
            if model:
                cmd.extend(["--model", model])
            return cmd + self.extra_args

        if self.provider == "gemini":
            cmd = [resolved, "--acp"]
            if model:
                cmd.extend(["-m", model])
            return cmd + self.extra_args

        # OpenAI / Anthropic / custom ACP binary (e.g. codex-acp, claude-agent-acp)
        cmd = [resolved]
        if self.provider in ("openai", "anthropic"):
            cmd.append("--acp")
        if model:
            cmd.extend(["--model", model])
        return cmd + self.extra_args

    def _stop_acp_unlocked(self) -> None:
        proc = self._acp_proc
        self._acp_proc = None
        self._acp_session_id = None
        self._acp_initialized = False
        self._acp_system_sent = False
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _ensure_acp_session_unlocked(self, model: str) -> str:
        if (
            self._acp_proc is None
            or self._acp_proc.poll() is not None
            or (model and model != self._acp_model)
        ):
            self._stop_acp_unlocked()
            resolved = self._effective_binary()
            cmd = self._acp_launch_cmd(resolved, model)
            logger.info("Starting %s ACP subprocess: %s", self.label, " ".join(cmd))
            try:
                self._acp_proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=str(self._scratch_dir),
                    bufsize=1,
                )
            except Exception as exc:
                raise CodingCliError(f"Failed to start {self.label} ACP subprocess: {exc}") from exc

            self._acp_model = model
            self._acp_req_id = 0
            self._acp_initialized = False
            self._acp_session_id = None
            self._acp_system_sent = False

        if not self._acp_initialized:
            init_res = self._acp_rpc_unlocked(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientInfo": {"name": "dilly-ai-stratos", "version": __version__},
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                },
            )
            prompt_caps = (init_res.get("agentCapabilities") or {}).get("promptCapabilities") or {}
            self._acp_supports_image = bool(prompt_caps.get("image", True))
            self._acp_initialized = True

        if not self._acp_session_id:
            sess_res = self._acp_rpc_unlocked(
                "session/new",
                {
                    "cwd": str(self._scratch_dir.resolve()),
                    "mcpServers": [],
                },
            )
            session_id = sess_res.get("sessionId") or sess_res.get("session_id")
            if not session_id:
                raise CodingCliError(f"{self.label} ACP `session/new` returned no sessionId: {sess_res}")
            self._acp_session_id = str(session_id)
            self._acp_system_sent = False

        return self._acp_session_id

    def _acp_send_unlocked(self, payload: dict[str, Any]) -> None:
        proc = self._acp_proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise CodingCliError(f"{self.label} ACP process is not running.")
        proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        proc.stdin.flush()

    def _acp_rpc_unlocked(
        self,
        method: str,
        params: dict[str, Any],
        collect_chunks: list[str] | None = None,
    ) -> dict[str, Any]:
        self._acp_req_id += 1
        req_id = self._acp_req_id
        self._acp_send_unlocked({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})

        proc = self._acp_proc
        assert proc is not None and proc.stdout is not None
        deadline = time.monotonic() + self.timeout_s

        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                stderr_tail = ""
                if proc.stderr and proc.poll() is not None:
                    try:
                        stderr_tail = strip_ansi(proc.stderr.read()).strip()[-300:]
                    except Exception:
                        pass
                raise CodingCliError(
                    f"{self.label} ACP closed unexpectedly during `{method}`."
                    + (f" stderr: {stderr_tail}" if stderr_tail else "")
                )

            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if msg.get("id") == req_id and ("result" in msg or "error" in msg):
                if msg.get("error") is not None:
                    err = msg["error"]
                    err_msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise CodingCliError(f"{self.label} ACP `{method}` error: {err_msg}")
                res = msg.get("result")
                return res if isinstance(res, dict) else {}

            if "id" in msg and "method" in msg:
                self._handle_acp_server_request_unlocked(msg)
                continue

            if msg.get("method") == "session/update" and collect_chunks is not None:
                update = (msg.get("params") or {}).get("update") or {}
                if (update.get("sessionUpdate") or update.get("type")) == "agent_message_chunk":
                    content = update.get("content")
                    if isinstance(content, dict) and content.get("type") == "text":
                        collect_chunks.append(str(content.get("text") or ""))
                    elif isinstance(content, str):
                        collect_chunks.append(content)

        raise CodingCliError(f"Timed out waiting for {self.label} ACP `{method}`.")

    def _handle_acp_server_request_unlocked(self, msg: dict[str, Any]) -> None:
        req_id = msg["id"]
        method = msg.get("method", "")
        if method == "session/request_permission":
            options = (msg.get("params") or {}).get("options") or []
            reject_id = next(
                (
                    opt.get("optionId")
                    for opt in options
                    if isinstance(opt, dict) and str(opt.get("kind", "")).startswith("reject")
                ),
                None,
            )
            outcome: dict[str, Any] = (
                {"outcome": "selected", "optionId": reject_id}
                if reject_id
                else {"outcome": "cancelled"}
            )
            self._acp_send_unlocked({"jsonrpc": "2.0", "id": req_id, "result": {"outcome": outcome}})
            return

        self._acp_send_unlocked(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method '{method}' not supported by STRATOS"},
            }
        )

    def _write_frame_file(self, image_b64: str) -> Path:
        frame_path = self._scratch_dir / "latest_screen.jpg"
        frame_path.write_bytes(base64.b64decode(image_b64))
        return frame_path

    def _chat_via_acp(self, model: str, messages: list[dict[str, Any]]) -> AgentDecision:
        system_text, user_text, image_b64 = _extract_latest_turn(messages)
        frame_path = self._write_frame_file(image_b64) if image_b64 else None

        with self._lock:
            if (
                self._acp_session_id
                and self.acp_rollover_turns > 0
                and self._acp_turn_count >= self.acp_rollover_turns
            ):
                logger.info(
                    "Rolling over %s ACP session after %d turns to keep context fresh.",
                    self.label,
                    self._acp_turn_count,
                )
                self._acp_session_id = None
                self._acp_system_sent = False
                self._acp_turn_count = 0

            def _send_once() -> tuple[dict[str, Any], list[str]]:
                session_id = self._ensure_acp_session_unlocked(model)
                prompt_blocks: list[dict[str, Any]] = []

                prefix = ""
                if not self._acp_system_sent and system_text:
                    prefix = (
                        f"{system_text}\n\n"
                        "IMPORTANT FOR CODING CLI:\n"
                        "- Do NOT run shell commands, edit files, or invoke workspace tools.\n"
                        "- STRATOS executes desktop actions under its own safety gate.\n"
                        "- Reply ONLY with ONE valid JSON object matching this schema:\n"
                        f"{json.dumps(decision_json_schema())}\n\n"
                    )
                    self._acp_system_sent = True

                full_text = f"{prefix}{user_text}"
                if frame_path and not self._acp_supports_image:
                    full_text += f"\n\nLatest desktop screenshot file: {frame_path}"
                prompt_blocks.append({"type": "text", "text": full_text})

                if image_b64 and self._acp_supports_image:
                    prompt_blocks.append(
                        {"type": "image", "data": image_b64, "mimeType": "image/jpeg"}
                    )

                local_chunks: list[str] = []
                res = self._acp_rpc_unlocked(
                    "session/prompt",
                    {"sessionId": session_id, "prompt": prompt_blocks},
                    collect_chunks=local_chunks,
                )
                return res, local_chunks

            try:
                result, chunks = _send_once()
                self._acp_turn_count += 1
            except CodingCliError as exc:
                err_low = str(exc).lower()
                ctx_overflow = any(
                    k in err_low for k in ("context", "too long", "token limit", "maximum", "exceed")
                )
                if self._acp_proc is None or self._acp_proc.poll() is not None:
                    self._stop_acp_unlocked()
                if ctx_overflow:
                    logger.info(
                        "%s ACP hit context limit; rolling over to a fresh session.", self.label
                    )
                    self._acp_session_id = None
                    self._acp_system_sent = False
                    self._acp_turn_count = 0
                    result, chunks = _send_once()
                    self._acp_turn_count += 1
                else:
                    raise

        combined = "".join(chunks).strip()
        if not combined and isinstance(result.get("text"), str):
            combined = result["text"].strip()
        if not combined:
            raise CodingCliError(f"{self.label} ACP returned no assistant text.")
        try:
            return parse_agent_decision(combined)
        except Exception as exc:
            raise CodingCliError(
                f"{self.label} returned invalid action JSON ({exc}): {combined[:300]}"
            ) from exc

    # ------------------------------------------------------------------
    # Transport B: Headless per-turn CLI (codex exec, claude -p, gemini -p, devin --print)
    # ------------------------------------------------------------------

    def _build_headless_prompt(
        self,
        messages: list[dict[str, Any]],
        frame_path: Path | None,
    ) -> str:
        system_text, user_text, _img = _extract_latest_turn(messages)
        history_lines: list[str] = []
        for msg in messages[:-1]:
            role = msg.get("role")
            if role in ("user", "assistant"):
                snippet = str(msg.get("content") or "").strip()
                if snippet:
                    history_lines.append(f"[{role.upper()}]: {snippet[:600]}")

        parts = [
            system_text,
            "IMPORTANT: Do NOT run shell commands or modify files. Inspect the screenshot image and output ONLY a single valid JSON object matching this schema:",
            json.dumps(decision_json_schema()),
        ]
        if history_lines:
            parts.append("RECENT SESSION HISTORY:\n" + "\n".join(history_lines[-16:]))
        if frame_path is not None:
            if self.provider == "openai":
                parts.append(f"The current desktop screenshot is attached via --image ({frame_path}).")
            elif self.provider == "gemini":
                parts.append(f"CURRENT SCREENSHOT IMAGE: @{frame_path.name} ({frame_path})")
            else:
                parts.append(
                    f"CURRENT SCREENSHOT IMAGE PATH (use Read to view this image file before deciding): {frame_path}"
                )
        parts.append(f"CURRENT TURN:\n{user_text}")
        return "\n\n".join(p for p in parts if p)

    def _chat_via_headless(self, model: str, messages: list[dict[str, Any]]) -> AgentDecision:
        resolved = self._effective_binary()
        _sys, _usr, image_b64 = _extract_latest_turn(messages)
        frame_path = self._write_frame_file(image_b64) if image_b64 else None
        prompt_text = self._build_headless_prompt(messages, frame_path)

        stdin_payload: str | None = None
        output_file: Path | None = None

        if self.provider == "openai":
            output_file = self._scratch_dir / "codex_last_message.txt"
            if output_file.exists():
                output_file.unlink()
            cmd = [
                resolved,
                "exec",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-o",
                str(output_file),
            ]
            if frame_path is not None:
                cmd.extend(["--image", str(frame_path)])
            if model:
                cmd.extend(["--model", model])
            cmd.extend(self.extra_args)
            cmd.append("-")
            stdin_payload = prompt_text

        elif self.provider == "anthropic":
            cmd = [
                resolved,
                "-p",
                "--output-format",
                "json",
                "--allowedTools",
                "Read",
                "--permission-mode",
                "dontAsk",
            ]
            if model:
                cmd.extend(["--model", model])
            cmd.extend(self.extra_args)
            stdin_payload = prompt_text

        elif self.provider == "gemini":
            cmd = [resolved, "-p", prompt_text, "--output-format", "json"]
            if model:
                cmd.extend(["-m", model])
            cmd.extend(self.extra_args)

        elif self.provider in ("devin", "devin-fed"):
            prompt_file = self._scratch_dir / "prompt.txt"
            prompt_file.write_text(prompt_text, encoding="utf-8")
            cmd = [resolved]
            cfg_path = self._effective_devin_config()
            if cfg_path:
                cmd.extend(["--config", cfg_path])
            cmd.extend(
                [
                    "--print",
                    "--prompt-file",
                    str(prompt_file),
                    "--respect-workspace-trust",
                    "false",
                ]
            )
            if model:
                cmd.extend(["--model", model])
            cmd.extend(self.extra_args)

        else:
            # Generic custom headless CLI: pipe prompt on stdin.
            cmd = [resolved]
            if model:
                cmd.extend(["--model", model])
            cmd.extend(self.extra_args)
            stdin_payload = prompt_text

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if stdin_payload is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(self._scratch_dir),
            )
            self._headless_proc = proc
            stdout, stderr = proc.communicate(input=stdin_payload, timeout=self.timeout_s)
        except subprocess.TimeoutExpired as exc:
            if self._headless_proc is not None:
                self._headless_proc.kill()
            raise CodingCliError(f"{self.label} timed out after {self.timeout_s:.0f}s.") from exc
        except Exception as exc:
            raise CodingCliError(f"Failed executing {self.label}: {exc}") from exc
        finally:
            self._headless_proc = None

        if proc.returncode != 0:
            err = strip_ansi((stderr or stdout or "").strip())
            raise CodingCliError(
                f"{self.label} exited with code {proc.returncode}: {err[:300]}"
            )

        raw_out = ""
        if output_file is not None and output_file.is_file():
            raw_out = output_file.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_out:
            raw_out = _unwrap_cli_json_envelope(stdout)

        if not raw_out:
            raise CodingCliError(f"{self.label} returned empty output.")

        try:
            return parse_agent_decision(raw_out)
        except Exception as exc:
            raise CodingCliError(
                f"{self.label} returned invalid action JSON ({exc}): {raw_out[:300]}"
            ) from exc
