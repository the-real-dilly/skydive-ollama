"""Per-step timing clocks (JSONL telemetry), replay table, and latency benchmark."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import SkydiveConfig


def default_runs_log_path() -> Path:
    return SkydiveConfig.default_config_path().with_name("runs.jsonl")


@dataclass
class StepTiming:
    """Millisecond breakdown of a single STRATOS agent step."""

    ts: float
    step: int
    provider: str
    model: str
    action: str
    capture_ms: float = 0.0
    uia_ms: float = 0.0
    inference_ms: float = 0.0
    dispatch_ms: float = 0.0
    settle_ms: float = 0.0
    total_ms: float = 0.0
    instant: bool = False

    def summary_line(self) -> str:
        if self.instant:
            return f"[Timing] INSTANT total={self.total_ms:.1f}ms (dispatch={self.dispatch_ms:.1f}ms)"
        return (
            f"[Timing] cap={self.capture_ms:.0f}ms uia={self.uia_ms:.0f}ms "
            f"llm={self.inference_ms:.0f}ms act={self.dispatch_ms:.0f}ms "
            f"settle={self.settle_ms:.0f}ms total={self.total_ms:.0f}ms"
        )


def record_step_timing(timing: StepTiming, path: Path | None = None) -> None:
    """Append a timing record as a JSONL line (best-effort, never raises)."""
    target = path or default_runs_log_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(timing)) + "\n")
    except Exception:
        pass


def load_recent_timings(limit: int = 20, path: Path | None = None) -> list[dict]:
    target = path or default_runs_log_path()
    if not target.exists():
        return []
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict] = []
    for line in lines[-limit:]:
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def format_replay_table(limit: int = 20, path: Path | None = None) -> str:
    rows = load_recent_timings(limit=limit, path=path)
    if not rows:
        return "No recorded STRATOS runs yet."
    header = (
        f"{'Step':>4}  {'Cap(ms)':>7}  {'UIA(ms)':>7}  {'LLM(ms)':>8}  "
        f"{'Act(ms)':>7}  {'Tot(ms)':>8}  Action"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{int(r.get('step', 0)):>4}  "
            f"{float(r.get('capture_ms', 0)):>7.0f}  "
            f"{float(r.get('uia_ms', 0)):>7.0f}  "
            f"{float(r.get('inference_ms', 0)):>8.0f}  "
            f"{float(r.get('dispatch_ms', 0)):>7.0f}  "
            f"{float(r.get('total_ms', 0)):>8.0f}  "
            f"{str(r.get('action', ''))[:42]}"
        )
    avg_tot = sum(float(r.get("total_ms", 0)) for r in rows) / len(rows)
    avg_llm = sum(float(r.get("inference_ms", 0)) for r in rows) / len(rows)
    lines.append(sep)
    lines.append(f"Average over {len(rows)} step(s): LLM={avg_llm:.0f}ms | Total={avg_tot:.0f}ms")
    return "\n".join(lines)


def run_benchmark(config: SkydiveConfig, frames: int = 5) -> str:
    """Benchmark capture, UIA scan, and provider health latency."""
    from .capture import ScreenCapturer
    from .providers import create_provider
    from .uia import collect_ui_elements

    lines = [f"STRATOS Latency Benchmark ({config.provider} / {config.active_model_name() or 'default'})"]
    try:
        cap = ScreenCapturer()
        t0 = time.perf_counter()
        last_frame = None
        for _ in range(frames):
            last_frame = cap.capture(
                monitor_index=config.monitor_index,
                max_width=config.capture_max_width,
                show_grid=config.show_coordinate_grid,
                jpeg_quality=config.jpeg_quality,
            )
        cap_ms = ((time.perf_counter() - t0) / frames) * 1000.0
        lines.append(f"  Capture ({config.capture_max_width}px, Q{config.jpeg_quality}): {cap_ms:.1f} ms/frame")
        if last_frame is not None:
            t1 = time.perf_counter()
            els = collect_ui_elements(last_frame.monitor)
            uia_ms = (time.perf_counter() - t1) * 1000.0
            lines.append(f"  Windows UIA scan: {uia_ms:.1f} ms ({len(els)} controls)")
    except Exception as exc:
        lines.append(f"  Capture benchmark unavailable in this environment: {exc}")

    provider = create_provider(config)
    try:
        t2 = time.perf_counter()
        ok, msg = provider.health_check()
        hc_ms = (time.perf_counter() - t2) * 1000.0
        lines.append(f"  Provider health check: {hc_ms:.1f} ms [{'OK' if ok else 'FAIL'}] {msg}")
    finally:
        provider.close()
    return "\n".join(lines)
