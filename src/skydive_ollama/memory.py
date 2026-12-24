"""Persistent long-term memory stored on disk across STRATOS restarts."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from .config import SkydiveConfig

logger = logging.getLogger(__name__)


def default_memory_path() -> Path:
    return SkydiveConfig.default_config_path().with_name("memory.json")


class LongTermMemory:
    """Stores user preferences, people, and recurring facts across sessions."""

    def __init__(self, path: Path | None = None, max_items: int = 60) -> None:
        self.path = path or default_memory_path()
        self.max_items = max_items
        self._lock = threading.Lock()
        self._facts: list[str] = []
        self.load()

    def load(self) -> list[str]:
        with self._lock:
            if not self.path.exists():
                self._facts = []
                return []
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self._facts = [str(x).strip()[:240] for x in data if str(x).strip()][
                        -self.max_items :
                    ]
            except Exception as exc:
                logger.warning("Failed to load long-term memory from %s: %s", self.path, exc)
                self._facts = []
            return list(self._facts)

    def _save_unlocked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self._facts, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:
            logger.warning("Failed to save long-term memory to %s: %s", self.path, exc)

    def add(self, fact: str) -> bool:
        cleaned = " ".join(fact.split()).strip()[:240]
        if not cleaned:
            return False
        low = cleaned.lower()
        with self._lock:
            if any(f.lower() == low for f in self._facts):
                return False
            self._facts.append(cleaned)
            if len(self._facts) > self.max_items:
                del self._facts[: -self.max_items]
            self._save_unlocked()
            return True

    def clear(self) -> None:
        with self._lock:
            self._facts.clear()
            self._save_unlocked()

    def all_facts(self) -> list[str]:
        with self._lock:
            return list(self._facts)

    def format_for_prompt(self) -> str:
        facts = self.all_facts()
        if not facts:
            return ""
        lines = "\n".join(f"- {f}" for f in facts[-30:])
        return f"\nLONG-TERM MEMORY (persisted across sessions):\n{lines}\n"
