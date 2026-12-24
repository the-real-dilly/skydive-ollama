"""Advanced Debug Mode: saves per-step screenshots, prompts, raw decisions, and timing metadata."""

from __future__ import annotations

import base64
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def default_debug_root() -> Path:
    root = Path.home() / ".dilly-ai" / "stratos" / "debug"
    root.mkdir(parents=True, exist_ok=True)
    return root


class DebugRecorder:
    """Writes structured per-step debug snapshots to disk and prunes old sessions."""

    def __init__(self, root: Path | None = None, max_sessions: int = 5) -> None:
        self.root = root or default_debug_root()
        self.max_sessions = max_sessions
        self._session_dir: Path | None = None

    @property
    def session_dir(self) -> Path:
        if self._session_dir is None:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self._session_dir = self.root / f"session_{stamp}"
            self._session_dir.mkdir(parents=True, exist_ok=True)
            self._prune_old_sessions()
        return self._session_dir

    def _prune_old_sessions(self) -> None:
        try:
            sessions = sorted(
                (p for p in self.root.iterdir() if p.is_dir() and p.name.startswith("session_")),
                key=lambda p: p.name,
            )
            for old in sessions[: -self.max_sessions]:
                shutil.rmtree(old, ignore_errors=True)
        except Exception:
            pass

    def record_step(
        self,
        step: int,
        image_b64: str,
        prompt: str,
        decision_json: str,
        meta: dict[str, Any],
    ) -> Path | None:
        """Save screen.jpg, prompt.txt, decision.json, and meta.json for a single step."""
        try:
            step_dir = self.session_dir / f"step_{step:04d}"
            step_dir.mkdir(parents=True, exist_ok=True)
            if image_b64:
                (step_dir / "screen.jpg").write_bytes(base64.b64decode(image_b64))
            (step_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            (step_dir / "decision.json").write_text(decision_json, encoding="utf-8")
            (step_dir / "meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            return step_dir
        except Exception as exc:
            logger.debug("DebugRecorder failed to write step %d: %s", step, exc)
            return None
