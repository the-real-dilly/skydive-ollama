"""Background task scheduler for recurring interval and daily STRATOS automations."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime

from .config import ScheduledTask

logger = logging.getLogger(__name__)


class TaskScheduler:
    """Runs enabled ScheduledTask items on interval or daily HH:MM schedules."""

    def __init__(
        self,
        get_tasks: Callable[[], list[ScheduledTask]],
        is_busy: Callable[[], bool],
        on_trigger: Callable[[ScheduledTask], None],
        poll_interval_s: float = 15.0,
    ) -> None:
        self._get_tasks = get_tasks
        self._is_busy = is_busy
        self._on_trigger = on_trigger
        self._poll_interval_s = poll_interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_interval_run: dict[str, float] = {}
        self._last_daily_run: dict[str, str] = {}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="stratos-scheduler"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def check_due(self, now_ts: float | None = None, now_dt: datetime | None = None) -> list[ScheduledTask]:
        """Evaluate due tasks once (pure helper for testing & background loop)."""
        ts = time.monotonic() if now_ts is None else now_ts
        dt = datetime.now() if now_dt is None else now_dt
        hhmm = dt.strftime("%H:%M")
        today = dt.strftime("%Y-%m-%d")
        due: list[ScheduledTask] = []

        for task in self._get_tasks():
            if not task.enabled or not task.prompt.strip():
                continue
            key = f"{task.name}:{task.prompt[:32]}"
            fired = False
            if task.daily_time.strip() == hhmm and self._last_daily_run.get(key) != f"{today} {hhmm}":
                self._last_daily_run[key] = f"{today} {hhmm}"
                fired = True
            elif task.interval_minutes > 0:
                last = self._last_interval_run.get(key)
                if last is None:
                    self._last_interval_run[key] = ts
                elif (ts - last) >= task.interval_minutes * 60.0:
                    self._last_interval_run[key] = ts
                    fired = True
            if fired:
                due.append(task)
        return due

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                if not self._is_busy():
                    for task in self.check_due():
                        if self._stop.is_set() or self._is_busy():
                            break
                        logger.info("Scheduled task triggered: %s", task.name)
                        self._on_trigger(task)
            except Exception as exc:
                logger.debug("Scheduler tick error: %s", exc)
            self._stop.wait(self._poll_interval_s)
