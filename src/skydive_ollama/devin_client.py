"""Devin Federal CLI (`devin-fed`) client supporting ACP stdio JSON-RPC and `--print` mode."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import DevinFedConfig, DevinTransport
from .models import AgentDecision, decision_json_schema, parse_agent_decision
from .providers import ProviderError, ProviderModelInfo

logger = logging.getLogger(__name__)

_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def resolve_devin_binary(binary: str = "devin-fed") -> str | None:
    """Resolve the configured `devin-fed` (or custom) CLI executable on PATH or absolute path."""
    candidate = binary.strip() or "devin-fed"
    expanded = Path(candidate).expanduser()
    if expanded.is_file():
        return str(expanded)

    found = shutil.which(candidate)
    if found:
        return found

    # Common user install locations for Devin / Federal Devin CLI.
    home = Path.home()
    extra_dirs = [
        home / ".local" / "bin",
        home / ".devin" / "bin",
        home / "bin",
        Path("/usr/local/bin"),
        Path("/opt/homebrew/bin"),
    ]
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        extra_dirs.extend(
            [
                local_app / "Programs" / "devin-fed",
                local_app / "devin" / "devin-fed" / "bin",
                local_app / "devin" / "bin",
            ]
        )

    names = [candidate]
    if os.name == "nt" and not candidate.lower().endswith(".exe"):
        names.append(f"{candidate}.exe")

    for directory in extra_dirs:
        for name in names:
            path = directory / name
            if path.is_file():
                return str(path)
    return None


def parse_devin_models_output(raw_output: str) -> list[ProviderModelInfo]:
    """Parse output of `devin-fed models list --format json` (with plain-text fallback)."""
    cleaned = strip_ansi(raw_output).strip()
    if not cleaned:
        return []

    # Try JSON first (handles list[str], list[dict], or {"models": [...]})
    try:
        parsed = json.loads(cleaned)
        items: list[Any] = []
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            for key in ("models", "data", "items"):
                if isinstance(parsed.get(key), list):
                    items = parsed[key]
                    break
            if not items:
                # Could be grouped by family: {"Claude": [...], "OpenAI": [...]}
                for family_name, group in parsed.items():
                    if isinstance(group, list):
                        for entry in group:
                            if isinstance(entry, dict):
                                entry = {**entry, "_family": family_name}
                            items.append(entry)

        models: list[ProviderModelInfo] = []
        seen: set[str] = set()
        for item in items:
            if isinstance(item, str):
                name = item.strip()
                label = name
                family = ""
            elif isinstance(item, dict):
                name = str(
                    item.get("id")
                    or item.get("name")
                    or item.get("slug")
                    or item.get("model")
                    or ""
                ).strip()
                display = str(item.get("display_name") or item.get("displayName") or "").strip()
                family = str(item.get("family") or item.get("_family") or "").strip()
                label = f"{name} — {display}" if display and display != name else name
            else:
                continue

            if name and name not in seen:
                seen.add(name)
                models.append(ProviderModelInfo(name=name, display_label=label, is_vision=True, family=family))
        if models:
            return models
    except json.JSONDecodeError:
        pass

    # Fallback: parse non-empty model tokens from plain text output.
    models = []
    seen = set()
    for line in cleaned.splitlines():
        token = line.strip().lstrip("•*- ").split()[0] if line.strip() else ""
        if not token or token.endswith(":") or token.lower() in ("model", "models", "available", "pinned"):
            continue
        if token not in seen:
            seen.add(token)
            models.append(ProviderModelInfo(name=token, display_label=token, is_vision=True))
    return models


class DevinFedError(ProviderError):
    """Raised when `devin-fed` CLI is missing, unauthenticated, or returns an error."""


class DevinFedClient:
    """Connects Skydive to the Devin Federal CLI (`devin-fed`) via ACP stdio or `--print`."""

    def __init__(
        self,
        binary: str = "devin-fed",
        transport: DevinTransport = "acp",
        default_model: str = "",
        config_path: str = "",
        permission_mode: str = "normal",
        extra_args: list[str] | None = None,
        timeout_s: float = 90.0,
    ) -> None:
        self.binary = binary.strip() or "devin-fed"
        self.transport: DevinTransport = transport
        self.default_model = default_model.strip()
        self.config_path = config_path.strip()
        self.permission_mode = permission_mode.strip() or "normal"
        self.extra_args = list(extra_args or [])
        self.timeout_s = timeout_s

        # Isolated scratch dir outside any Git repo (per Devin CLI isolation guidance).
        self._scratch_dir = Path(tempfile.mkdtemp(prefix="skydive-devin-fed-"))
        self._lock = threading.Lock()

        # ACP persistent subprocess state
        self._acp_proc: subprocess.Popen[str] | None = None
        self._acp_model: str = ""
        self._acp_session_id: str | None = None
        self._acp_req_id: int = 0
        self._acp_initialized: bool = False
        self._acp_system_sent: bool = False
        self._acp_supports_image: bool = True

        # Active `--print` subprocess handle for instant cancellation
        self._print_proc: subprocess.Popen[str] | None = None

    def _effective_config_path(self) -> str | None:
        if self.config_path:
            return str(Path(self.config_path).expanduser())
        default_fed = DevinFedConfig.default_fed_config_path()
        if default_fed.is_file():
            return str(default_fed)
        return None

    def _base_cmd(self) -> list[str]:
        resolved = resolve_devin_binary(self.binary)
        if not resolved:
            raise DevinFedError(
                f"Cannot find '{self.binary}' on PATH. Install the Federal Devin CLI or set the binary path in Settings."
            )
        cmd = [resolved]
        cfg_path = self._effective_config_path()
        if cfg_path and self.transport == "print":
            cmd.extend(["--config", cfg_path])
        return cmd

    def health_check(self) -> tuple[bool, str]:
        """Verify that `devin-fed` exists, prints its version, and check authentication status."""
        resolved = resolve_devin_binary(self.binary)
        if not resolved:
            return (
                False,
                f"Devin-Fed CLI ('{self.binary}') not found on PATH. Install devin-fed or set its path in Settings.",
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
            version_str = strip_ansi((ver.stdout or ver.stderr or "").strip()).splitlines()[0] if (ver.stdout or ver.stderr) else ""
        except Exception as exc:
            return False, f"Failed to execute {resolved}: {exc}"

        auth_note = ""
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
                    f"Found {version_str or resolved}, but not signed in. Run `{self.binary} auth login` first. ({auth_text[:160]})",
                )
            if auth_text:
                auth_note = f" — {auth_text.splitlines()[0]}"
        except Exception:
            # Older/custom builds may not implement `auth status`; version check already succeeded.
            pass

        label = version_str or resolved
        return True, f"Connected to {label} ({self.transport.upper()} mode){auth_note}"

    def list_models(self) -> list[ProviderModelInfo]:
        """Discover models available to the authenticated Federal Devin account."""
        resolved = resolve_devin_binary(self.binary)
        if not resolved:
            raise DevinFedError(f"Devin-Fed CLI ('{self.binary}') not found on PATH.")

        try:
            proc = subprocess.run(
                [resolved, "models", "list", "--format", "json"],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
        except Exception as exc:
            raise DevinFedError(f"Failed to list models from {self.binary}: {exc}") from exc

        if proc.returncode != 0:
            err = strip_ansi((proc.stderr or proc.stdout or "").strip())
            raise DevinFedError(f"`{self.binary} models list` failed (exit {proc.returncode}): {err[:240]}")

        return parse_devin_models_output(proc.stdout)

    def chat_decision(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
    ) -> AgentDecision:
        """Ask Devin-Fed CLI for the next structured AgentDecision using ACP or `--print`."""
        del temperature  # Devin CLI manages sampling internally per model profile
        chosen_model = (model or self.default_model).strip()
        if self.transport == "print":
            return self._chat_via_print(chosen_model, messages)
        return self._chat_via_acp(chosen_model, messages)

    def reset_session(self) -> None:
        """Start a fresh Devin conversation session (called when Reset Memory is triggered)."""
        with self._lock:
            self._acp_session_id = None
            self._acp_system_sent = False

    def cancel(self) -> None:
        """Abort an in-flight ACP prompt or `--print` subprocess immediately."""
        proc_print = self._print_proc
        if proc_print is not None and proc_print.poll() is None:
            try:
                proc_print.terminate()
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

    def __enter__(self) -> DevinFedClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Transport A: Agent Client Protocol (ACP) JSON-RPC 2.0 over stdio
    # ------------------------------------------------------------------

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
        # Restart ACP subprocess if not running or model changed.
        if (
            self._acp_proc is None
            or self._acp_proc.poll() is not None
            or (model and model != self._acp_model)
        ):
            self._stop_acp_unlocked()
            resolved = resolve_devin_binary(self.binary)
            if not resolved:
                raise DevinFedError(
                    f"Cannot find '{self.binary}' on PATH. Install devin-fed or set the binary path in Settings."
                )

            cmd = [resolved, "acp"]
            if model:
                cmd.extend(["--model", model])
            cmd.extend(self.extra_args)

            logger.info("Starting Devin-Fed ACP subprocess: %s", " ".join(cmd))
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
                raise DevinFedError(f"Failed to start `{self.binary} acp`: {exc}") from exc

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
                    "clientInfo": {"name": "skydive-ollama", "version": __version__},
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                },
            )
            prompt_caps = (init_res.get("agentCapabilities") or {}).get("promptCapabilities") or {}
            if "image" in prompt_caps:
                self._acp_supports_image = bool(prompt_caps["image"])
            else:
                self._acp_supports_image = True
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
                raise DevinFedError(f"Devin ACP `session/new` did not return a sessionId: {sess_res}")
            self._acp_session_id = str(session_id)
            self._acp_system_sent = False

        return self._acp_session_id

    def _acp_send_unlocked(self, payload: dict[str, Any]) -> None:
        proc = self._acp_proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise DevinFedError("Devin-Fed ACP process is not running.")
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        proc.stdin.write(line)
        proc.stdin.flush()

    def _read_stderr_tail_unlocked(self) -> str:
        proc = self._acp_proc
        if proc is None or proc.stderr is None:
            return ""
        if proc.poll() is None:
            return ""
        try:
            return strip_ansi(proc.stderr.read()).strip()[-300:]
        except Exception:
            return ""

    def _acp_rpc_unlocked(
        self,
        method: str,
        params: dict[str, Any],
        collect_chunks: list[str] | None = None,
    ) -> dict[str, Any]:
        self._acp_req_id += 1
        req_id = self._acp_req_id
        self._acp_send_unlocked(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params,
            }
        )

        proc = self._acp_proc
        assert proc is not None and proc.stdout is not None
        deadline = time.monotonic() + self.timeout_s

        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                stderr_tail = self._read_stderr_tail_unlocked()
                raise DevinFedError(
                    f"Devin-Fed ACP process closed unexpectedly during `{method}`."
                    + (f" stderr: {stderr_tail}" if stderr_tail else "")
                )

            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                logger.debug("Ignoring non-JSON stdout line from devin-fed acp: %s", raw[:120])
                continue

            # 1. Response to our request
            if msg.get("id") == req_id and ("result" in msg or "error" in msg):
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    err_msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise DevinFedError(f"Devin-Fed ACP `{method}` error: {err_msg}")
                result = msg.get("result")
                return result if isinstance(result, dict) else {}

            # 2. Agent-initiated JSON-RPC request (e.g. session/request_permission)
            if "id" in msg and "method" in msg:
                self._handle_acp_server_request_unlocked(msg)
                continue

            # 3. Streaming notification (`session/update`)
            if msg.get("method") == "session/update" and collect_chunks is not None:
                text_chunk = self._extract_acp_update_text(msg.get("params"))
                if text_chunk:
                    collect_chunks.append(text_chunk)

        raise DevinFedError(f"Timed out after {self.timeout_s:.0f}s waiting for Devin-Fed ACP `{method}`.")

    def _handle_acp_server_request_unlocked(self, msg: dict[str, Any]) -> None:
        """Reject autonomous host tool execution requests; Skydive owns desktop execution."""
        req_id = msg["id"]
        method = msg.get("method", "")
        if method == "session/request_permission":
            # Pick a reject option if provided, otherwise return cancelled outcome per ACP spec.
            options = (msg.get("params") or {}).get("options") or []
            reject_id = None
            for opt in options:
                if isinstance(opt, dict) and str(opt.get("kind", "")).startswith("reject"):
                    reject_id = opt.get("optionId")
                    break
            outcome: dict[str, Any] = (
                {"outcome": "selected", "optionId": reject_id}
                if reject_id
                else {"outcome": "cancelled"}
            )
            self._acp_send_unlocked({"jsonrpc": "2.0", "id": req_id, "result": {"outcome": outcome}})
            return

        # Unsupported client method
        self._acp_send_unlocked(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method '{method}' not supported by Skydive client"},
            }
        )

    @staticmethod
    def _extract_acp_update_text(params: Any) -> str:
        if not isinstance(params, dict):
            return ""
        update = params.get("update")
        if not isinstance(update, dict):
            return ""
        kind = update.get("sessionUpdate") or update.get("type")
        if kind != "agent_message_chunk":
            return ""
        content = update.get("content")
        if isinstance(content, dict) and content.get("type") == "text":
            return str(content.get("text") or "")
        if isinstance(content, str):
            return content
        return ""

    def _write_frame_file(self, image_b64: str) -> Path:
        frame_path = self._scratch_dir / "latest_screen.jpg"
        frame_path.write_bytes(base64.b64decode(image_b64))
        return frame_path

    def _chat_via_acp(self, model: str, messages: list[dict[str, Any]]) -> AgentDecision:
        system_text, user_text, image_b64 = _extract_latest_turn(messages)
        frame_path = self._write_frame_file(image_b64) if image_b64 else None

        with self._lock:
            session_id = self._ensure_acp_session_unlocked(model)
            prompt_blocks: list[dict[str, Any]] = []

            prefix = ""
            if not self._acp_system_sent and system_text:
                prefix = (
                    f"{system_text}\n\n"
                    "IMPORTANT FOR DEVIN CLI:\n"
                    "- Do NOT run shell commands, edit files, or invoke workspace tools.\n"
                    "- Skydive executes desktop actions for you.\n"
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
                    {
                        "type": "image",
                        "data": image_b64,
                        "mimeType": "image/jpeg",
                    }
                )

            chunks: list[str] = []
            try:
                result = self._acp_rpc_unlocked(
                    "session/prompt",
                    {"sessionId": session_id, "prompt": prompt_blocks},
                    collect_chunks=chunks,
                )
            except DevinFedError:
                # Reset broken ACP process so the next attempt starts clean.
                if self._acp_proc is None or self._acp_proc.poll() is not None:
                    self._stop_acp_unlocked()
                raise

        combined = "".join(chunks).strip()
        if not combined and isinstance(result.get("text"), str):
            combined = result["text"].strip()
        if not combined:
            stop_reason = result.get("stopReason") or result.get("stop_reason") or "unknown"
            raise DevinFedError(
                f"Devin-Fed ACP returned no assistant text (stopReason={stop_reason})."
            )

        try:
            return parse_agent_decision(combined)
        except Exception as exc:
            raise DevinFedError(
                f"Devin-Fed returned invalid action JSON ({exc}): {combined[:300]}"
            ) from exc

    # ------------------------------------------------------------------
    # Transport B: Non-interactive `--print --prompt-file` headless mode
    # ------------------------------------------------------------------

    def _chat_via_print(self, model: str, messages: list[dict[str, Any]]) -> AgentDecision:
        system_text, user_text, image_b64 = _extract_latest_turn(messages)
        frame_path = self._write_frame_file(image_b64) if image_b64 else None

        # Include compact recent history since `--print` is stateless per invocation.
        history_lines: list[str] = []
        for msg in messages[:-1]:
            role = msg.get("role")
            if role in ("user", "assistant"):
                snippet = str(msg.get("content") or "").strip()
                if snippet:
                    history_lines.append(f"[{role.upper()}]: {snippet[:600]}")

        prompt_parts = [
            system_text,
            "IMPORTANT: Do NOT run shell commands or modify files. Inspect the screenshot image and output ONLY a single valid JSON object matching this schema:",
            json.dumps(decision_json_schema()),
        ]
        if history_lines:
            prompt_parts.append("RECENT SESSION HISTORY:\n" + "\n".join(history_lines[-8:]))
        if frame_path is not None:
            prompt_parts.append(
                f"CURRENT SCREENSHOT IMAGE PATH (read/view this image file to see the screen): {frame_path}"
            )
        prompt_parts.append(f"CURRENT TURN:\n{user_text}")

        prompt_file = self._scratch_dir / "prompt.txt"
        prompt_file.write_text("\n\n".join(p for p in prompt_parts if p), encoding="utf-8")

        cmd = self._base_cmd()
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
        if self.permission_mode:
            cmd.extend(["--permission-mode", self.permission_mode])
        cmd.extend(self.extra_args)

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(self._scratch_dir),
            )
            self._print_proc = proc
            stdout, stderr = proc.communicate(timeout=self.timeout_s)
        except subprocess.TimeoutExpired as exc:
            if self._print_proc is not None:
                self._print_proc.kill()
            raise DevinFedError(
                f"`{self.binary} --print` timed out after {self.timeout_s:.0f}s."
            ) from exc
        except Exception as exc:
            raise DevinFedError(f"Failed running `{self.binary} --print`: {exc}") from exc
        finally:
            self._print_proc = None

        if proc.returncode != 0:
            err = strip_ansi((stderr or stdout or "").strip())
            raise DevinFedError(
                f"`{self.binary} --print` failed (exit {proc.returncode}): {err[:300]}"
            )

        output = strip_ansi(stdout).strip()
        if not output:
            raise DevinFedError(f"`{self.binary} --print` returned empty output.")

        try:
            return parse_agent_decision(output)
        except Exception as exc:
            raise DevinFedError(
                f"Devin-Fed returned invalid action JSON ({exc}): {output[:300]}"
            ) from exc


def _extract_latest_turn(messages: list[dict[str, Any]]) -> tuple[str, str, str | None]:
    """Extract (system_prompt, latest_user_text, latest_base64_image) from Ollama-style messages."""
    system_text = ""
    user_text = ""
    image_b64: str | None = None

    for msg in messages:
        if msg.get("role") == "system":
            system_text = str(msg.get("content") or "")

    for msg in reversed(messages):
        if msg.get("role") == "user":
            user_text = str(msg.get("content") or "")
            imgs = msg.get("images")
            if isinstance(imgs, list) and imgs:
                image_b64 = str(imgs[-1])
            break

    return system_text, user_text, image_b64
