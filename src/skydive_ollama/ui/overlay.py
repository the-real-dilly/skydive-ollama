"""Transparent click-through screen overlay for pointers, highlights, ripples, and sticky notes."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from ..models import MonitorBounds, OverlayAnnotation


@dataclass
class _CursorRipple:
    nx: int
    ny: int
    label: str
    created_at: float
    duration_s: float = 1.6


class DismissibleNoteCard(QWidget):
    """Floating on-screen note with a hoverable upper-left × button (just like Skydive)."""

    closed = Signal(str)

    def __init__(
        self,
        annotation: OverlayAnnotation,
        panel_bg: str = "#11141c",
        panel_text: str = "#f3f6fb",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.annotation_id = annotation.id
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        accent = annotation.color or "#38bdf8"
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 12, 8)
        layout.setSpacing(8)

        close_btn = QPushButton("×", self)
        close_btn.setFixedSize(20, 20)
        close_btn.setToolTip("Dismiss note")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setStyleSheet(
            f"""
            QPushButton {{
                background: rgba(255, 255, 255, 0.12);
                color: {panel_text};
                border: none;
                border-radius: 10px;
                font-weight: bold;
                font-size: 13px;
            }}
            QPushButton:hover {{
                background: #f43f5e;
                color: white;
            }}
            """
        )
        close_btn.clicked.connect(self._on_close)

        text_label = QLabel(annotation.text or annotation.label, self)
        text_label.setWordWrap(True)
        text_label.setMaximumWidth(280)
        text_label.setStyleSheet(
            f"""
            QLabel {{
                color: {panel_text};
                font-size: 13px;
                font-weight: 500;
                background: transparent;
            }}
            """
        )

        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addWidget(text_label)

        self._bg_color = QColor(panel_bg)
        self._bg_color.setAlpha(235)
        self._accent = QColor(accent)
        self.adjustSize()

    def _on_close(self) -> None:
        self.closed.emit(self.annotation_id)
        self.close()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(1.5, 1.5, self.width() - 3.0, self.height() - 3.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 12.0, 12.0)

        painter.fillPath(path, self._bg_color)
        pen = QPen(self._accent, 2.0)
        painter.setPen(pen)
        painter.drawPath(path)


class ScreenOverlayWindow(QWidget):
    """Full-screen transparent click-through overlay for Skydive guidance & cursor animations."""

    annotations_changed = Signal(int)

    def __init__(
        self,
        monitor: MonitorBounds | None = None,
        accent_color: str = "#38bdf8",
        panel_bg: str = "#11141c",
        panel_text: str = "#f3f6fb",
        show_border_glow: bool = True,
    ) -> None:
        super().__init__()
        self.monitor = monitor or MonitorBounds(index=1, left=0, top=0, width=1920, height=1080)
        self.accent_color = accent_color
        self.panel_bg = panel_bg
        self.panel_text = panel_text
        self.show_border_glow = show_border_glow

        self._annotations: list[OverlayAnnotation] = []
        self._note_widgets: dict[str, DismissibleNoteCard] = {}
        self._ripples: list[_CursorRipple] = []
        self._debug_boxes: list[tuple[int, int, int, int, str]] = []
        self._debug_masks: list[tuple[int, int, int, int]] = []
        self._debug_hud_text: str = ""
        self._agent_state: str = "idle"
        self._phase: float = 0.0

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self.set_monitor(self.monitor)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)  # ~30fps smooth lightweight animation
        self._anim_timer.timeout.connect(self._tick)
        self._anim_timer.start()

    def set_monitor(self, monitor: MonitorBounds) -> None:
        self.monitor = monitor
        self.setGeometry(QRect(monitor.left, monitor.top, monitor.width, monitor.height))
        self.update()

    def apply_appearance(
        self,
        accent_color: str,
        panel_bg: str,
        panel_text: str,
        show_border_glow: bool,
    ) -> None:
        self.accent_color = accent_color
        self.panel_bg = panel_bg
        self.panel_text = panel_text
        self.show_border_glow = show_border_glow
        self.update()

    def set_agent_state(self, state: str) -> None:
        self._agent_state = state
        self.update()

    def add_annotation(self, ann: OverlayAnnotation) -> None:
        self._annotations.append(ann)
        if ann.kind == "note":
            card = DismissibleNoteCard(
                ann,
                panel_bg=self.panel_bg,
                panel_text=self.panel_text,
            )
            sx, sy = self.monitor.norm_to_screen(ann.x, ann.y)
            # Keep the sticky note comfortably inside monitor bounds.
            nx = min(max(self.monitor.left + 12, sx), self.monitor.left + self.monitor.width - card.width() - 12)
            ny = min(max(self.monitor.top + 60, sy), self.monitor.top + self.monitor.height - card.height() - 12)
            card.move(nx, ny)
            card.closed.connect(self.remove_annotation)
            card.show()
            self._note_widgets[ann.id] = card

        self.annotations_changed.emit(len(self._annotations))
        self.update()

    def remove_annotation(self, annotation_id: str) -> None:
        self._annotations = [a for a in self._annotations if a.id != annotation_id]
        card = self._note_widgets.pop(annotation_id, None)
        if card is not None:
            card.close()
        self.annotations_changed.emit(len(self._annotations))
        self.update()

    def clear_annotations(self) -> None:
        self._annotations.clear()
        for card in list(self._note_widgets.values()):
            card.close()
        self._note_widgets.clear()
        self.annotations_changed.emit(0)
        self.update()

    def show_cursor_target(self, nx: int, ny: int, label: str = "") -> None:
        self._ripples.append(_CursorRipple(nx=nx, ny=ny, label=label, created_at=time.monotonic()))
        self.update()

    def annotation_count(self) -> int:
        return len(self._annotations)

    def _tick(self) -> None:
        now = time.monotonic()
        had_ripples = bool(self._ripples)
        self._ripples = [r for r in self._ripples if (now - r.created_at) < r.duration_s]
        needs_repaint = (
            bool(self._annotations)
            or bool(self._ripples)
            or had_ripples
            or (self.show_border_glow and self._agent_state not in ("idle", "error"))
        )
        if needs_repaint:
            self._phase = (self._phase + 0.14) % (2.0 * math.pi)
            self.update()

    def _state_glow_color(self) -> QColor | None:
        mapping = {
            "watching": QColor(self.accent_color),
            "thinking": QColor("#a855f7"),
            "acting": QColor(self.accent_color),
            "guiding": QColor("#10b981"),
            "awaiting_approval": QColor("#f59e0b"),
            "paused": QColor("#f59e0b"),
        }
        return mapping.get(self._agent_state)

    def _norm_to_local(self, nx: int, ny: int) -> tuple[float, float]:
        lx = (max(0, min(1000, nx)) / 1000.0) * self.width()
        ly = (max(0, min(1000, ny)) / 1000.0) * self.height()
        return lx, ly

    def set_debug_hud(
        self,
        boxes: list[tuple[int, int, int, int, str]],
        masks: list[tuple[int, int, int, int]],
        hud_text: str,
    ) -> None:
        self._debug_boxes = list(boxes)
        self._debug_masks = list(masks)
        self._debug_hud_text = hud_text
        self.update()

    def clear_debug_hud(self) -> None:
        self._debug_boxes.clear()
        self._debug_masks.clear()
        self._debug_hud_text = ""
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 1. Subtle ambient screen-edge glow when active
        glow = self._state_glow_color()
        if self.show_border_glow and glow is not None:
            pulse = 0.55 + 0.45 * math.sin(self._phase)
            for inset, base_alpha, width in ((2, 110, 4), (7, 45, 6)):
                c = QColor(glow)
                c.setAlpha(int(base_alpha * pulse))
                painter.setPen(QPen(c, width))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(
                    QRectF(inset, inset, self.width() - inset * 2, self.height() - inset * 2),
                    14.0,
                    14.0,
                )

        # 2. Live Visual Debug HUD (UIA boxes, password masks, latency pill)
        if self._debug_boxes or self._debug_masks or self._debug_hud_text:
            self._draw_debug_hud(painter)

        # 3. Teaching overlay annotations (pointers and highlights)
        for ann in self._annotations:
            if ann.kind == "point":
                self._draw_pointer(painter, ann)
            elif ann.kind == "highlight":
                self._draw_highlight(painter, ann)

        # 4. Animated cursor ripples when Skydive clicks/moves
        now = time.monotonic()
        for ripple in self._ripples:
            self._draw_ripple(painter, ripple, now)

    def _draw_debug_hud(self, painter: QPainter) -> None:
        from PySide6.QtGui import QFont

        font = QFont("Consolas", 9)
        painter.setFont(font)

        # UIA control bounding boxes (cyan)
        for nx, ny, nw, nh, label in self._debug_boxes:
            x0, y0 = self._norm_to_local(nx, ny)
            w = (nw / 1000.0) * self.width()
            h = (nh / 1000.0) * self.height()
            painter.setPen(QPen(QColor(56, 189, 248, 190), 1.4))
            painter.setBrush(QColor(56, 189, 248, 22))
            painter.drawRect(QRectF(x0, y0, w, h))
            if label:
                painter.setPen(QColor(186, 230, 253, 230))
                painter.drawText(int(x0) + 3, max(12, int(y0) - 2), label)

        # Password redaction zones (red dashed)
        for nx, ny, nw, nh in self._debug_masks:
            x0, y0 = self._norm_to_local(nx, ny)
            w = (nw / 1000.0) * self.width()
            h = (nh / 1000.0) * self.height()
            pen = QPen(QColor(244, 63, 94, 220), 2.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(244, 63, 94, 45))
            painter.drawRect(QRectF(x0, y0, w, h))
            painter.setPen(QColor(254, 205, 211))
            painter.drawText(int(x0) + 4, int(y0) + 14, "REDACTED")

        # Compact latency HUD pill (top-left)
        if self._debug_hud_text:
            rect = QRectF(14, 14, min(620, max(240, len(self._debug_hud_text) * 7 + 24)), 28)
            path = QPainterPath()
            path.addRoundedRect(rect, 8.0, 8.0)
            painter.fillPath(path, QColor(11, 18, 32, 220))
            painter.setPen(QPen(QColor(245, 158, 11, 210), 1.2))
            painter.drawPath(path)
            painter.setPen(QColor(254, 243, 199))
            painter.drawText(
                rect.adjusted(10, 0, -10, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._debug_hud_text,
            )

    def _draw_pointer(self, painter: QPainter, ann: OverlayAnnotation) -> None:
        px, py = self._norm_to_local(ann.x, ann.y)
        color = QColor(ann.color or self.accent_color)
        bounce = 6.0 * math.sin(self._phase * 1.4)

        # Pulsing target ring
        ring_radius = 12.0 + 4.0 * math.sin(self._phase)
        ring_color = QColor(color)
        ring_color.setAlpha(210)
        painter.setPen(QPen(ring_color, 3.0))
        painter.setBrush(QColor(color.red(), color.green(), color.blue(), 45))
        painter.drawEllipse(QPointF(px, py), ring_radius, ring_radius)

        # Glowing directional arrow pointing down-left toward target
        tip = QPointF(px + 10 + bounce * 0.5, py - 10 - bounce * 0.5)
        tail = QPointF(tip.x() + 34, tip.y() - 34)
        painter.setPen(QPen(color, 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(tail, tip)
        painter.drawLine(tip, QPointF(tip.x() + 14, tip.y() - 2))
        painter.drawLine(tip, QPointF(tip.x() + 2, tip.y() - 14))

        if ann.label:
            self._draw_badge(painter, tail.x() - 10, tail.y() - 28, ann.label, color)

    def _draw_highlight(self, painter: QPainter, ann: OverlayAnnotation) -> None:
        cx, cy = self._norm_to_local(ann.x, ann.y)
        rw = max(24.0, (ann.width / 1000.0) * self.width())
        rh = max(20.0, (ann.height / 1000.0) * self.height())
        rect = QRectF(cx - rw / 2.0, cy - rh / 2.0, rw, rh)
        color = QColor(ann.color or self.accent_color)

        fill = QColor(color)
        fill.setAlpha(38)
        painter.setBrush(fill)
        painter.setPen(QPen(color, 3.0))

        if ann.shape == "circle":
            painter.drawEllipse(rect)
        else:
            painter.drawRoundedRect(rect, 10.0, 10.0)

        if ann.label:
            self._draw_badge(painter, rect.left(), max(16.0, rect.top() - 30.0), ann.label, color)

    def _draw_ripple(self, painter: QPainter, ripple: _CursorRipple, now: float) -> None:
        progress = min(1.0, max(0.0, (now - ripple.created_at) / ripple.duration_s))
        px, py = self._norm_to_local(ripple.nx, ripple.ny)
        color = QColor(self.accent_color)
        alpha = int(220 * (1.0 - progress))
        color.setAlpha(alpha)

        radius = 10.0 + progress * 44.0
        painter.setPen(QPen(color, 3.0 * (1.0 - 0.5 * progress)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(px, py), radius, radius)

        dot_color = QColor(self.accent_color)
        dot_color.setAlpha(min(255, int(255 * (1.0 - progress * 0.7))))
        painter.setBrush(dot_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(px, py), 5.0, 5.0)

        if ripple.label and progress < 0.8:
            self._draw_badge(painter, px + 16.0, py - 24.0, ripple.label, dot_color)

    def _draw_badge(
        self,
        painter: QPainter,
        x: float,
        y: float,
        text: str,
        border_color: QColor,
    ) -> None:
        font = QFont("Sans Serif", 10, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(text)
        th = fm.height()

        pad_x, pad_y = 10.0, 5.0
        bx = min(max(8.0, x), self.width() - tw - pad_x * 2 - 8.0)
        by = min(max(8.0, y), self.height() - th - pad_y * 2 - 8.0)
        rect = QRectF(bx, by, tw + pad_x * 2, th + pad_y * 2)

        bg = QColor(self.panel_bg)
        bg.setAlpha(232)
        painter.setBrush(bg)
        painter.setPen(QPen(border_color, 1.5))
        painter.drawRoundedRect(rect, 8.0, 8.0)

        painter.setPen(QColor(self.panel_text))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
