"""
Always-on-top sim coach HUD: mini line, estimated 4-corner loads, Δ vs ghost.

Not live LiDAR, not TPMS, not driving advice.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from src.visualization.driver_hud import (
    driver_view_frame, format_delta, format_sector_table, ghost_delta,
    sample_at_s, sector_compare_rows,
)
from src.visualization.lap_replay import interpolate_playback


def _u_color(u):
    u = float(np.clip(u if u is not None else 0.0, 0.0, 1.15))
    if u < 0.55:
        t = u / 0.55
        r, g, b = 40, int(140 + 80 * t), 70
    elif u < 0.90:
        t = (u - 0.55) / 0.35
        r, g, b = int(40 + 200 * t), int(200 - 80 * t), 50
    else:
        t = min((u - 0.90) / 0.25, 1.0)
        r, g, b = int(240 - 40 * t), int(120 - 90 * t), 40
    return QColor(r, g, b)


class TireBlock(QWidget):
    """2×2 corner loads. T is per-axle (estimated). Color is axle utilization."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(220)
        self._sample = {}

    def set_sample(self, sample):
        self._sample = dict(sample or {})
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#141414"))
        p.setPen(QColor("#888"))
        p.setFont(QFont("Menlo", 10))
        p.drawText(8, 16, "Tires  ·  estimated, not TPMS")

        samp = self._sample
        cells = (
            ("FL", samp.get("n_fl"), samp.get("t_front"), samp.get("u_front")),
            ("FR", samp.get("n_fr"), samp.get("t_front"), samp.get("u_front")),
            ("RL", samp.get("n_rl"), samp.get("t_rear"), samp.get("u_rear")),
            ("RR", samp.get("n_rr"), samp.get("t_rear"), samp.get("u_rear")),
        )
        pad, gap = 10, 8
        top = 24
        cw = (w - 2 * pad - gap) / 2.0
        ch = (h - top - pad - gap) / 2.0
        for i, (name, n, t_c, u) in enumerate(cells):
            col, row = i % 2, i // 2
            x = pad + col * (cw + gap)
            y = top + row * (ch + gap)
            p.setBrush(_u_color(u))
            p.setPen(QPen(QColor("#333"), 1))
            p.drawRoundedRect(int(x), int(y), int(cw), int(ch), 8, 8)
            p.setPen(QColor("#111"))
            p.setFont(QFont("Menlo", 12, QFont.Bold))
            p.drawText(int(x + 8), int(y + 22), name)
            n_txt = "—" if n is None else f"{n / 9.81:5.0f} kg"
            t_txt = "—" if t_c is None else f"{t_c:5.0f} °C"
            u_txt = "—" if u is None else f"u {u:4.2f}"
            p.setFont(QFont("Menlo", 11))
            p.drawText(int(x + 8), int(y + 44), n_txt)
            p.drawText(int(x + 8), int(y + 64), t_txt)
            p.drawText(int(x + 8), int(y + 84), u_txt)


class DriverHudDialog(QDialog):
    """Popup coach overlay. Follows Lap replay's sim clock."""

    useGhostClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Driver HUD  ·  sim coach")
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.resize(480, 820)
        self._track = None
        self._result = None
        self._ghost = None
        self._ax = None
        self._line_art = None
        self._left_art = None
        self._right_art = None
        self._fill = None

        self.setStyleSheet(
            "QDialog { background: #111; color: #eee; }"
            "QLabel { color: #eee; }"
            "QPushButton { background: #2a2a2a; color: #eee; padding: 6px 10px; "
            "border: 1px solid #444; border-radius: 4px; }"
            "QPushButton:hover { background: #3a3a3a; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        self.delta_lbl = QLabel("Δ  —")
        self.delta_lbl.setAlignment(Qt.AlignCenter)
        self.delta_lbl.setStyleSheet("font-size: 42px; font-weight: 700; font-family: Menlo;")
        layout.addWidget(self.delta_lbl)

        self.lap_lbl = QLabel("Lap  —")
        self.lap_lbl.setAlignment(Qt.AlignCenter)
        self.lap_lbl.setStyleSheet("font-size: 16px; font-family: Menlo; color: #aaa;")
        layout.addWidget(self.lap_lbl)

        self.speed_lbl = QLabel("— km/h")
        self.speed_lbl.setAlignment(Qt.AlignCenter)
        self.speed_lbl.setStyleSheet("font-size: 22px; font-family: Menlo;")
        layout.addWidget(self.speed_lbl)

        self.sector_lbl = QLabel("No sectors.")
        self.sector_lbl.setAlignment(Qt.AlignLeft)
        self.sector_lbl.setStyleSheet(
            "font-size: 13px; font-family: Menlo; color: #ddd; background: #1a1a1a; "
            "padding: 8px;"
        )
        layout.addWidget(self.sector_lbl)

        self.fig = Figure(figsize=(4.6, 3.2), facecolor="#111")
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setStyleSheet("background: #111;")
        layout.addWidget(self.canvas, 1)

        self.tires = TireBlock()
        layout.addWidget(self.tires, 1)

        note = QLabel(
            "Forward view of the optimized line (not a 3D game, not in-car). "
            "Sectors vs last lap (ghost) on this track. Not TPMS, not driving advice."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(note)

        row = QHBoxLayout()
        self.ghost_btn = QPushButton("Use this lap as ghost")
        self.ghost_btn.clicked.connect(self.useGhostClicked.emit)
        row.addWidget(self.ghost_btn)
        layout.addLayout(row)

    def set_live(self, track, result, ghost=None):
        self._track = track
        self._result = result
        self._ghost = ghost
        self._draw_view()
        self.ghost_btn.setEnabled(result is not None)
        if result is not None:
            self.update_state(interpolate_playback(result.profile, 0.0))

    def set_ghost(self, ghost):
        self._ghost = ghost
        if self._result is not None:
            st_s = float(np.asarray(self._result.profile["s"], dtype=float)[0])
            self._refresh_delta(st_s)

    def update_state(self, st):
        if self._result is None or st is None:
            return
        self._update_view(st)
        self.speed_lbl.setText(f"{st['v_kmh']:.0f} km/h")
        samp = sample_at_s(self._result, st["s"])
        self.tires.set_sample(samp)
        self._refresh_delta(st["s"], live_t=st.get("t"), lap=st.get("lap_time"))

    def _refresh_delta(self, s, live_t=None, lap=None):
        dt = ghost_delta(self._result, self._ghost, s)
        self.delta_lbl.setText(f"Δ  {format_delta(dt)}")
        if dt is None:
            self.delta_lbl.setStyleSheet(
                "font-size: 42px; font-weight: 700; font-family: Menlo; color: #eee;"
            )
        elif dt < 0:
            self.delta_lbl.setStyleSheet(
                "font-size: 42px; font-weight: 700; font-family: Menlo; color: #3dcc7a;"
            )
        else:
            self.delta_lbl.setStyleSheet(
                "font-size: 42px; font-weight: 700; font-family: Menlo; color: #e05a4f;"
            )
        live_lap = float(lap) if lap is not None else (
            float(self._result.lap_time) if self._result is not None else 0.0
        )
        if self._ghost is None:
            self.lap_lbl.setText(f"Lap  {live_lap:.2f} s   ·   no ghost")
        else:
            self.lap_lbl.setText(
                f"Lap  {live_lap:.2f} s   vs ghost  {float(self._ghost.lap_time):.2f} s"
            )
        tq = live_t
        rows = sector_compare_rows(
            self._result, self._ghost, self._track, t_query=tq,
        )
        self.sector_lbl.setText(format_sector_table(rows))

    def _draw_view(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111, facecolor="#111")
        ax.axhspan(0.0, 0.55, color="#1c2a38", zorder=0)
        ax.axhspan(-1.25, 0.0, color="#2c2c28", zorder=0)
        ax.axhline(0.0, color="#8aa0b4", linewidth=0.8, zorder=1)
        self._ax = ax
        self._fill = None
        (self._left_art,) = ax.plot([], [], color="#e8e8e8", linewidth=1.5, zorder=3)
        (self._right_art,) = ax.plot([], [], color="#e8e8e8", linewidth=1.5, zorder=3)
        (self._line_art,) = ax.plot(
            [], [], color="#f0c040", linewidth=2.8, zorder=4, solid_capstyle="round",
        )
        ax.set_xlim(-1.55, 1.55)
        ax.set_ylim(-1.2, 0.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Driver view  ·  line on the road ahead", color="#ccc", fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _update_view(self, st):
        if self._track is None or self._result is None or self._line_art is None:
            return
        frame = driver_view_frame(
            self._track, self._result.profile,
            st["x"], st["y"], st.get("heading", 0.0), st["s"],
        )
        self._line_art.set_data(frame["line_u"], frame["line_v"])
        self._left_art.set_data(frame["left_u"], frame["left_v"])
        self._right_art.set_data(frame["right_u"], frame["right_v"])
        lu, lv = frame["left_u"], frame["left_v"]
        ru, rv = frame["right_u"], frame["right_v"]
        uu = np.concatenate([lu, ru[::-1]]) if lu.size and ru.size else np.array([])
        vv = np.concatenate([lv, rv[::-1]]) if lv.size and rv.size else np.array([])
        ok = np.isfinite(uu) & np.isfinite(vv)
        if self._fill is not None:
            self._fill.remove()
            self._fill = None
        if np.count_nonzero(ok) >= 3:
            self._fill = self._ax.fill(
                uu[ok], vv[ok], color="#4a4a40", zorder=2, linewidth=0,
            )[0]
        self.canvas.draw_idle()
