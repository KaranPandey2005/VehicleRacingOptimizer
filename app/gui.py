"""
Phase 8 GUI.

Pick a car, track, driving mode, weather, and racing-line type, then run the
existing Simulator. Plots reuse src.visualization.track_plot.

Run from the project root:
    python3 -m app.gui
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib
matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PySide6.QtCore import QThread, Qt, Signal, QTimer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QPushButton, QDoubleSpinBox, QSpinBox,
    QSplitter,
    QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from app.session import (
    LINE_MODES, MODES, OUTPUT_DIR, TRACKS_DIR, TRACK_FACTORIES, WEATHER,
    SessionSpec, get_track, run_session, slow_run_warning, vehicle_files,
)
from src.simulation.results import save_run
from src.visualization.track_plot import (
    list_corner_insets, overlay_has_xy, plot_single_corner_inset, plot_speed_map,
    plot_telemetry, plot_track, telemetry_panel_count,
)
from src.visualization.lap_replay import (
    draw_replay_static, draw_speedometer, interpolate_playback,
    playback_clock, sector_layout, sector_times,
)
from src.visualization.driver_hud import sector_compare_rows
from src.validation.correlate import (
    compare_speed, load_gpx_overlay, load_speed_csv, load_target,
    plot_speed_correlation,
)
from app.hud import DriverHudDialog


class LapReplayPanel(QWidget):
    """Animated QSS playback: sector map, speedometer, sector and lap clocks."""

    hudRequested = Signal()
    stateChanged = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._track = None
        self._result = None
        self._sectors = []
        self._sector_dt = []
        self._ghost = None
        self._lap = 0.0
        self._vmax = 250.0
        self._sim_t = 0.0
        self._playing = False
        self._car = None
        self._ax_map = None
        self._ax_speedo = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(7.5, 6.4))
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas, 1)

        self.hud = QLabel("Run a lap to replay it on the map.")
        self.hud.setWordWrap(True)
        self.hud.setStyleSheet("font-family: monospace; font-size: 13px;")
        layout.addWidget(self.hud)

        controls = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.pause_btn = QPushButton("Pause")
        self.restart_btn = QPushButton("Restart")
        self.play_btn.setEnabled(False)
        self.pause_btn.setEnabled(False)
        self.restart_btn.setEnabled(False)
        self.rate_box = QComboBox()
        for rate, label in ((1, "1×"), (2, "2×"), (4, "4×"), (8, "8×"), (16, "16×")):
            self.rate_box.addItem(label, rate)
        self.rate_box.setCurrentIndex(2)
        self.loop_box = QCheckBox("Loop")
        self.loop_box.setChecked(True)
        self.hud_btn = QPushButton("Open HUD")
        self.hud_btn.setEnabled(False)
        controls.addWidget(self.play_btn)
        controls.addWidget(self.pause_btn)
        controls.addWidget(self.restart_btn)
        controls.addWidget(QLabel("Rate"))
        controls.addWidget(self.rate_box)
        controls.addWidget(self.loop_box)
        controls.addWidget(self.hud_btn)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.play_btn.clicked.connect(self.play)
        self.pause_btn.clicked.connect(self.pause)
        self.restart_btn.clicked.connect(self.restart)
        self.hud_btn.clicked.connect(self.hudRequested.emit)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._placeholder()

    def _placeholder(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.text(0.5, 0.5, "Run a lap, then press Play.\n"
                "The dot follows QSS v(s) — slower in braking, faster on straights.",
                ha="center", va="center")
        ax.set_axis_off()
        self.canvas.draw_idle()
        if hasattr(self, "hud_btn"):
            self.hud_btn.setEnabled(False)

    def stop(self):
        self._playing = False
        self._timer.stop()

    def set_result(self, track, result, ghost=None):
        self.stop()
        self._track = track
        self._result = result
        self._ghost = ghost
        length = float(np.sum(result.profile["ds"]))
        self._sectors = sector_layout(track, length=length)
        self._sector_dt, self._lap = sector_times(result.profile, self._sectors)
        self._sim_t = 0.0
        self.fig.clear()
        gs = self.fig.add_gridspec(1, 5)
        self._ax_map = self.fig.add_subplot(gs[0, :4])
        self._ax_speedo = self.fig.add_subplot(gs[0, 4])
        self._vmax = max(draw_replay_static(track, result, self._ax_map, self._sectors), 80.0)
        st = interpolate_playback(result.profile, 0.0)
        self._car, = self._ax_map.plot(
            [st["x"]], [st["y"]], "o", color="black",
            markerfacecolor="yellow", markersize=12, zorder=6, label="car",
        )
        draw_speedometer(self._ax_speedo, st["v_kmh"], self._vmax)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.play_btn.setEnabled(True)
        self.pause_btn.setEnabled(True)
        self.restart_btn.setEnabled(True)
        self.hud_btn.setEnabled(True)
        self._render_hud(st)
        self.stateChanged.emit(st)
        self.play()

    def set_ghost(self, ghost):
        self._ghost = ghost
        if self._result is None:
            return
        st = interpolate_playback(self._result.profile, self._sim_t)
        self._render_hud(st)

    def play(self):
        if self._result is None:
            return
        if self._sim_t >= self._lap - 1e-9 and not self.loop_box.isChecked():
            self._sim_t = 0.0
        self._playing = True
        self._timer.start()

    def pause(self):
        self._playing = False
        self._timer.stop()

    def restart(self):
        self._sim_t = 0.0
        self._apply_state()
        self.play()

    def _tick(self):
        if not self._playing or self._result is None:
            return
        rate = float(self.rate_box.currentData() or 4)
        self._sim_t += 0.033 * rate
        if self._sim_t >= self._lap:
            if self.loop_box.isChecked():
                self._sim_t = self._sim_t % self._lap
            else:
                self._sim_t = self._lap
                self.pause()
        self._apply_state()

    def _apply_state(self):
        st = interpolate_playback(self._result.profile, self._sim_t)
        if self._car is not None:
            self._car.set_data([st["x"]], [st["y"]])
        if self._ax_speedo is not None:
            draw_speedometer(self._ax_speedo, st["v_kmh"], self._vmax)
        self.canvas.draw_idle()
        self._render_hud(st)
        self.stateChanged.emit(st)

    def _render_hud(self, st):
        shown, tq = playback_clock(self._sectors, self._sector_dt, st["t"], self._lap)
        rows = sector_compare_rows(
            self._result, self._ghost, self._track, t_query=st["t"],
        )
        split_rows = rows[:-1] if rows else []
        bits = []
        for i, (sec, val) in enumerate(zip(self._sectors, shown)):
            name = sec["name"]
            if val is None:
                bits.append(f"{name}:  —.——")
                continue
            delta = split_rows[i]["delta"] if i < len(split_rows) else None
            if delta is None:
                bits.append(f"{name}:  {val:6.2f} s")
            else:
                bits.append(f"{name}:  {val:6.2f} ({delta:+.2f})")
        bits.append(f"Lap:  {tq:7.2f} / {self._lap:.2f} s")
        bits.append(f"{st['v_kmh']:5.0f} km/h")
        self.hud.setText("   ·   ".join(bits))


class SimWorker(QThread):
    succeeded = Signal(object, object)
    failed = Signal(str)

    def __init__(self, spec: SessionSpec):
        super().__init__()
        self.spec = spec

    def run(self):
        try:
            track, result = run_session(self.spec)
            self.succeeded.emit(track, result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vehicle Racing Optimizer")
        self.resize(1280, 820)
        self._worker = None
        self._last_track = None
        self._last_result = None
        self._ghost_result = None
        self._hud = None
        self._corner_idx = []
        self._vehicles = vehicle_files()
        self._ref_trace = None
        self._csv_widths = {}

        root = QSplitter(Qt.Horizontal)
        self.setCentralWidget(root)
        root.addWidget(self._build_controls())
        root.addWidget(self._build_plots())
        root.setStretchFactor(0, 0)
        root.setStretchFactor(1, 1)
        root.setSizes([340, 940])

        self.statusBar().showMessage("Ready. Centerline on the rectangle is the fast path.")
        self._on_selection_changed()
        self._draw_track_preview()

    def _build_controls(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(300)
        layout = QVBoxLayout(panel)

        title = QLabel("Phase 8 — run a lap")
        title.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(title)
        blurb = QLabel(
            "Uses the same Simulator as the CLI. Load a meters CSV or a "
            "GPX recon lap (drive the middle of the road, then set Width). "
            "Optimized on a big file is slow; start with centerline."
        )
        blurb.setWordWrap(True)
        layout.addWidget(blurb)

        form = QFormLayout()
        self.vehicle_box = QComboBox()
        for name, path in self._vehicles:
            self.vehicle_box.addItem(name, path)
        self.track_box = QComboBox()
        for name in TRACK_FACTORIES:
            self.track_box.addItem(name, "")
        self.load_csv_btn = QPushButton("CSV…")
        self.load_csv_btn.setToolTip(
            "TUM-style meters centerline: x_m, y_m[, width_right, width_left[, z_m]]. "
            "Not lat/lon. Set Width for x,y-only files (default 12 m). φ = 0. "
            "Then pick centerline / shaped / optimized as usual."
        )
        self.load_gpx_btn = QPushButton("GPX…")
        self.load_gpx_btn.setToolTip(
            "Amateur recon lap: GPX track/route of lat/lon (optional ele). "
            "Converted to local meters and treated as the centerline. "
            "Drive the middle — a flying lap is the wrong map. Type Width "
            "(not in the file, default 12 m). φ = 0. Not NMEA / LiDAR."
        )
        track_row = QWidget()
        track_layout = QHBoxLayout(track_row)
        track_layout.setContentsMargins(0, 0, 0, 0)
        track_layout.addWidget(self.track_box, 1)
        track_layout.addWidget(self.load_csv_btn)
        track_layout.addWidget(self.load_gpx_btn)
        self.mode_box = QComboBox()
        self.mode_box.addItems(MODES)
        self.line_box = QComboBox()
        self.line_box.addItems(LINE_MODES)
        self.weather_box = QComboBox()
        self.weather_box.addItems(WEATHER)
        form.addRow("Vehicle", self.vehicle_box)
        form.addRow("Track", track_row)
        form.addRow("Mode", self.mode_box)
        form.addRow("Line", self.line_box)
        form.addRow("Weather", self.weather_box)
        self.laps_spin = QSpinBox()
        self.laps_spin.setRange(1, 20)
        self.laps_spin.setValue(1)
        self.laps_spin.setToolTip(
            "Laps on the frozen racing line. More than one is a stint "
            "(tires can warm, then wear). Replay Loop is still the last "
            "recorded lap."
        )
        form.addRow("Laps", self.laps_spin)
        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(4.0, 30.0)
        self.width_spin.setDecimals(1)
        self.width_spin.setSingleStep(0.5)
        self.width_spin.setValue(12.0)
        self.width_spin.setSuffix(" m")
        self.width_spin.setToolTip(
            "Ribbon width for an imported CSV or GPX. File left/right columns "
            "start at their mean sum; x,y-only and GPX start at 12 m. "
            "Factory tracks keep their own width. φ = 0."
        )
        form.addRow("Width", self.width_spin)
        layout.addLayout(form)

        self.hot_tires = QCheckBox("Hot tires (flying lap, T₀ = T_opt)")
        self.hot_tires.setChecked(True)
        self.hot_tires.setToolTip(
            "On: flying lap, tires start at T_opt. Off: standing start from "
            "the grid at rest, tires at track temperature (30 °C). Out-lap "
            "overrides this (blankets, flying prep). Does not retune μ."
        )
        layout.addWidget(self.hot_tires)

        self.out_lap = QCheckBox("Quali out-lap (blankets → prep → timed)")
        self.out_lap.setChecked(False)
        self.out_lap.setToolTip(
            "On: tires start at T_opt (blankets), lap 1 is a slower flying "
            "prep on the same line (u = 0.65), then a flying timed lap. "
            "Laps = 1 becomes out-lap + timed. Replay is the last/timed lap. "
            "Not a pit exit. Does not retune μ."
        )
        self.out_lap.toggled.connect(self._on_out_lap_toggled)
        layout.addWidget(self.out_lap)

        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #8a5a00;")
        layout.addWidget(self.hint)

        corner_hint = QLabel(
            "After a run, Lap replay plays the car at QSS speed with a "
            "speedometer and sector times vs last lap. Open HUD for a coach "
            "overlay (line, estimated tires, sector table vs last lap). Corners zooms a Spa "
            "turn (Eau Rouge, Pouhon, …) vs the centerline."
        )
        corner_hint.setWordWrap(True)
        layout.addWidget(corner_hint)

        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("Run lap")
        self.run_btn.setDefault(True)
        self.save_btn = QPushButton("Save plots")
        self.save_btn.setEnabled(False)
        self.ref_btn = QPushButton("Overlay v(s)…")
        self.ref_btn.setEnabled(False)
        self.ref_btn.setToolTip(
            "After a run: overlay a logged s,v CSV or a flying-lap GPX "
            "(timestamps → v, projected onto this map's s). Not a new track "
            "and not a μ fit. Drive the middle for the map; overlay is the hot lap."
        )
        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.save_btn)
        btn_row.addWidget(self.ref_btn)
        layout.addLayout(btn_row)

        self.summary = QTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setPlaceholderText("Lap summary will appear here.")
        layout.addWidget(self.summary, 1)

        note = QLabel(
            "Illustrative sim — overlay a logged v(s) CSV or a flying-lap "
            "GPX on Correlation; do not treat a pole delta as a reason to "
            "retune μ."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #555; font-size: 11px;")
        layout.addWidget(note)

        self.track_box.currentIndexChanged.connect(self._on_selection_changed)
        self.line_box.currentTextChanged.connect(self._on_selection_changed)
        self.width_spin.valueChanged.connect(self._on_width_changed)
        self.load_csv_btn.clicked.connect(self._load_track_csv)
        self.load_gpx_btn.clicked.connect(self._load_track_gpx)
        self.run_btn.clicked.connect(self._run)
        self.save_btn.clicked.connect(self._save_plots)
        self.ref_btn.clicked.connect(self._load_reference)
        return panel

    def _build_plots(self) -> QWidget:
        tabs = QTabWidget()
        self.speed_fig = Figure(figsize=(7.5, 6.2))
        self.speed_canvas = FigureCanvas(self.speed_fig)
        self.tel_fig = Figure(figsize=(7.5, 7.2))
        self.tel_canvas = FigureCanvas(self.tel_fig)

        corner_page = QWidget()
        corner_layout = QVBoxLayout(corner_page)
        corner_layout.setContentsMargins(0, 0, 0, 0)
        nav = QHBoxLayout()
        self.corner_prev = QPushButton("Previous")
        self.corner_next = QPushButton("Next")
        self.corner_box = QComboBox()
        self.corner_box.setEnabled(False)
        self.corner_prev.setEnabled(False)
        self.corner_next.setEnabled(False)
        nav.addWidget(self.corner_prev)
        nav.addWidget(self.corner_box, 1)
        nav.addWidget(self.corner_next)
        corner_layout.addLayout(nav)
        self.inset_fig = Figure(figsize=(7.5, 6.5))
        self.inset_canvas = FigureCanvas(self.inset_fig)
        corner_layout.addWidget(self.inset_canvas, 1)
        self.corner_box.currentIndexChanged.connect(self._draw_selected_corner)
        self.corner_prev.clicked.connect(lambda: self._nudge_corner(-1))
        self.corner_next.clicked.connect(lambda: self._nudge_corner(1))

        self.replay = LapReplayPanel()
        self.replay.hudRequested.connect(self._open_hud)
        self.replay.stateChanged.connect(self._push_hud_state)
        self.corr_fig = Figure(figsize=(7.5, 4.5))
        self.corr_canvas = FigureCanvas(self.corr_fig)
        tabs.addTab(self.speed_canvas, "Track / speed")
        tabs.addTab(self.replay, "Lap replay")
        tabs.addTab(self.tel_canvas, "Telemetry")
        tabs.addTab(corner_page, "Corners")
        tabs.addTab(self.corr_canvas, "Correlation")
        self.plot_tabs = tabs
        return tabs

    def _spec(self) -> SessionSpec:
        return SessionSpec(
            vehicle_path=self.vehicle_box.currentData(),
            track_key=self.track_box.currentText(),
            mode=self.mode_box.currentText(),
            line_mode=self.line_box.currentText(),
            weather=self.weather_box.currentText(),
            hot_tires=self.hot_tires.isChecked(),
            n_laps=int(self.laps_spin.value()),
            out_lap=self.out_lap.isChecked(),
            track_csv=str(self.track_box.currentData() or ""),
            track_width=(
                float(self.width_spin.value())
                if self.track_box.currentData() else None
            ),
        )

    def _add_csv_track(self, path: str) -> bool:
        path = os.path.abspath(path)
        kind = "GPX" if path.lower().endswith(".gpx") else "CSV"
        try:
            track = get_track("", track_csv=path)
        except Exception as exc:
            QMessageBox.warning(self, f"Could not load {kind}", str(exc))
            return False
        self._csv_widths.setdefault(path, float(track.width))
        for i in range(self.track_box.count()):
            if self.track_box.itemData(i) == path:
                self.track_box.setCurrentIndex(i)
                return True
        self.track_box.addItem(os.path.basename(path), path)
        self.track_box.setCurrentIndex(self.track_box.count() - 1)
        return True

    def _load_track_csv(self):
        start = TRACKS_DIR if os.path.isdir(TRACKS_DIR) else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load centerline CSV (meters x, y)",
            start,
            "CSV (*.csv);;All files (*)",
        )
        if path:
            self._add_csv_track(path)

    def _load_track_gpx(self):
        start = TRACKS_DIR if os.path.isdir(TRACKS_DIR) else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load GPX recon (lat/lon track — drive the middle)",
            start,
            "GPX (*.gpx);;All files (*)",
        )
        if path:
            self._add_csv_track(path)

    def _on_out_lap_toggled(self, on):
        if on:
            self.hot_tires.setChecked(True)
            self.hot_tires.setEnabled(False)
        else:
            self.hot_tires.setEnabled(True)

    def _sync_width_spin(self):
        csv = str(self.track_box.currentData() or "")
        self.width_spin.blockSignals(True)
        if not csv:
            try:
                track = get_track(self.track_box.currentText())
                self.width_spin.setValue(float(track.width))
            except Exception:
                self.width_spin.setValue(12.0)
            self.width_spin.setEnabled(False)
        else:
            if csv not in self._csv_widths:
                try:
                    track = get_track("", track_csv=csv)
                    self._csv_widths[csv] = float(track.width)
                except Exception:
                    self._csv_widths[csv] = 12.0
            self.width_spin.setValue(float(self._csv_widths[csv]))
            self.width_spin.setEnabled(True)
        self.width_spin.blockSignals(False)

    def _on_width_changed(self, value):
        csv = str(self.track_box.currentData() or "")
        if csv:
            self._csv_widths[csv] = float(value)
            if self._last_result is None:
                self._draw_track_preview()

    def _on_selection_changed(self, *_args):
        self._sync_width_spin()
        spec = self._spec()
        warn = slow_run_warning(
            spec.track_key, spec.line_mode, track_csv=spec.track_csv,
        )
        self.hint.setText(warn)
        if self._last_result is None:
            self._draw_track_preview()

    def _draw_track_preview(self):
        spec = self._spec()
        try:
            track = get_track(
                spec.track_key, track_csv=spec.track_csv,
                track_width=spec.track_width,
            )
        except Exception as exc:
            self.speed_fig.clear()
            ax = self.speed_fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Could not load track:\n{exc}", ha="center", va="center")
            ax.set_axis_off()
            self.speed_canvas.draw_idle()
            return
        self.speed_fig.clear()
        ax = self.speed_fig.add_subplot(111)
        plot_track(track, ax=ax)
        self.speed_fig.tight_layout()
        self.speed_canvas.draw_idle()
        self.tel_fig.clear()
        ax = self.tel_fig.add_subplot(111)
        ax.text(0.5, 0.5, "Run a lap to see telemetry", ha="center", va="center")
        ax.set_axis_off()
        self.tel_canvas.draw_idle()
        self.replay.stop()
        self.replay._placeholder()
        self._reset_corners_placeholder("Run a lap, then pick a corner here.")
        self._draw_correlation()

    def _run(self):
        if self._worker is not None and self._worker.isRunning():
            return
        spec = self._spec()
        self.run_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.ref_btn.setEnabled(False)
        self.replay.stop()
        self.statusBar().showMessage("Running…")
        self._worker = SimWorker(spec)
        self._worker.succeeded.connect(self._on_success)
        self._worker.failed.connect(self._on_fail)
        self._worker.finished.connect(lambda: self.run_btn.setEnabled(True))
        self._worker.start()

    def _on_success(self, track, result):
        if (self._last_result is not None
                and self._last_result.track_name == result.track_name):
            self._ghost_result = self._last_result
        elif self._last_result is not None:
            self._ghost_result = None
        self._last_track = track
        self._last_result = result
        self.summary.setPlainText(result.summary())
        self.save_btn.setEnabled(True)
        self.ref_btn.setEnabled(True)
        run_id = save_run(result)
        self.statusBar().showMessage(
            f"{result.lap_time:.2f} s  ·  {result.mode}  ·  {result.line_mode}  ·  {result.weather}"
            f"  ·  saved run #{run_id}"
        )
        self._draw_result(track, result)
        self.replay.set_result(track, result, ghost=self._ghost_result)
        self._load_corners(track, result)
        if self._hud is not None and self._hud.isVisible():
            self._hud.set_live(track, result, self._ghost_result)
        self.plot_tabs.setCurrentIndex(1)

    def _open_hud(self):
        if self._last_result is None or self._last_track is None:
            return
        if self._hud is None:
            self._hud = DriverHudDialog(self)
            self._hud.useGhostClicked.connect(self._lock_ghost)
        self._hud.set_live(self._last_track, self._last_result, self._ghost_result)
        self._hud.show()
        self._hud.raise_()
        self._hud.activateWindow()

    def _lock_ghost(self):
        if self._last_result is None:
            return
        self._ghost_result = self._last_result
        if self._hud is not None:
            self._hud.set_ghost(self._ghost_result)
        self.replay.set_ghost(self._ghost_result)

    def _push_hud_state(self, st):
        if self._hud is not None and self._hud.isVisible():
            self._hud.update_state(st)

    def _on_fail(self, message: str):
        self.statusBar().showMessage("Run failed")
        QMessageBox.critical(self, "Simulation failed", message)

    def _draw_result(self, track, result):
        self.speed_fig.clear()
        ax = self.speed_fig.add_subplot(111)
        plot_speed_map(track, result, ax=ax, overlay=self._ref_trace)
        self.speed_fig.tight_layout()
        self.speed_canvas.draw_idle()

        self.tel_fig.clear()
        n_ax = telemetry_panel_count(result.telemetry)
        self.tel_fig.subplots(n_ax, 1, sharex=True)
        plot_telemetry(result, fig=self.tel_fig)
        self.tel_canvas.draw_idle()
        self._draw_correlation()

    def _line_dict(self, result):
        name = result.vehicle_name.split("(")[0].strip()
        return {
            name: {
                "s": result.profile["s"],
                "x": result.profile["x"],
                "y": result.profile["y"],
                "offset": result.profile.get("offset"),
            }
        }

    def _reset_corners_placeholder(self, message):
        self.corner_box.blockSignals(True)
        self.corner_box.clear()
        self.corner_box.blockSignals(False)
        self.corner_box.setEnabled(False)
        self.corner_prev.setEnabled(False)
        self.corner_next.setEnabled(False)
        self._corner_idx = []
        self.inset_fig.clear()
        ax = self.inset_fig.add_subplot(111)
        ax.text(0.5, 0.5, message, ha="center", va="center")
        ax.set_axis_off()
        self.inset_canvas.draw_idle()

    def _load_corners(self, track, result):
        lines = self._line_dict(result)
        idx, titles = list_corner_insets(track, lines)
        self._corner_idx = list(idx)
        self.corner_box.blockSignals(True)
        self.corner_box.clear()
        for title in titles:
            self.corner_box.addItem(title.replace("\n", "  ·  "))
        self.corner_box.blockSignals(False)
        has = len(self._corner_idx) > 0
        self.corner_box.setEnabled(has)
        self.corner_prev.setEnabled(has)
        self.corner_next.setEnabled(has)
        if has:
            self.corner_box.setCurrentIndex(0)
            self._draw_selected_corner()
            self.plot_tabs.setTabText(3, f"Corners ({len(self._corner_idx)})")
        else:
            self._reset_corners_placeholder("No corners detected on this track.")
            self.plot_tabs.setTabText(3, "Corners")

    def _nudge_corner(self, delta):
        n = self.corner_box.count()
        if n == 0:
            return
        self.corner_box.setCurrentIndex((self.corner_box.currentIndex() + delta) % n)

    def _draw_selected_corner(self, *_args):
        i = self.corner_box.currentIndex()
        if i < 0 or i >= len(self._corner_idx) or self._last_result is None:
            return
        self.inset_fig.clear()
        ax = self.inset_fig.add_subplot(111)
        title = self.corner_box.currentText().replace("  ·  ", "\n")
        plot_single_corner_inset(
            self._last_track,
            self._line_dict(self._last_result),
            self._corner_idx[i],
            ax=ax,
            title=title,
            overlay=self._ref_trace,
        )
        self.inset_fig.tight_layout()
        self.inset_canvas.draw_idle()

    def _load_reference(self):
        start = os.path.join(os.path.dirname(__file__), "..", "data", "validation")
        path, _ok = QFileDialog.getOpenFileName(
            self,
            "Logged v(s) CSV or flying-lap GPX (overlay, not a map)",
            start,
            "Overlay (*.csv *.gpx);;CSV (*.csv);;GPX (*.gpx);;All files (*)",
        )
        if path:
            self._load_overlay_file(path)

    def _load_overlay_file(self, path: str) -> bool:
        try:
            if str(path).lower().endswith(".gpx"):
                if self._last_track is None:
                    raise ValueError(
                        "Run a lap first so the flying-lap GPX can project "
                        "onto that map. Overlay is not a new track."
                    )
                self._ref_trace = load_gpx_overlay(self._last_track, path)
            else:
                self._ref_trace = load_speed_csv(path)
        except (OSError, ValueError) as exc:
            kind = "GPX" if str(path).lower().endswith(".gpx") else "CSV"
            QMessageBox.critical(self, f"Could not load {kind}", str(exc))
            return False
        self._draw_correlation()
        self.plot_tabs.setCurrentIndex(self.plot_tabs.indexOf(self.corr_canvas))
        if self._last_result is None:
            return True
        stats = compare_speed(
            self._last_result.profile["s"],
            self._last_result.profile["v"],
            self._ref_trace["s"],
            self._ref_trace["v"],
        )
        extra = ""
        if "mean_abs_n_m" in self._ref_trace:
            extra = f"  ·  |n| {self._ref_trace['mean_abs_n_m']:.1f} m vs centerline"
        self.statusBar().showMessage(
            f"Overlay RMSE {stats['rmse_mps'] * 3.6:.1f} km/h  "
            f"(max |Δv| {stats['max_abs_mps'] * 3.6:.1f} km/h){extra} "
            f"— not a μ fit"
        )
        if overlay_has_xy(self._ref_trace):
            self._draw_result(self._last_track, self._last_result)
            if self._corner_idx:
                self._draw_selected_corner()
        return True

    def _draw_correlation(self):
        self.corr_fig.clear()
        ax = self.corr_fig.add_subplot(111)
        if self._last_result is None:
            ax.text(
                0.5, 0.5,
                "Run a lap, then Overlay v(s)… (CSV or flying-lap GPX).\n"
                "This tab is an overlay, not a μ fit.",
                ha="center", va="center",
            )
            ax.set_axis_off()
        else:
            result = self._last_result
            stats = None
            if self._ref_trace is not None:
                stats = compare_speed(
                    result.profile["s"], result.profile["v"],
                    self._ref_trace["s"], self._ref_trace["v"],
                )
            title = "Sim v(s) vs lap fraction — overlay, not a μ fit"
            note = f"sim {result.lap_time:.2f} s"
            if "spa" in result.track_name.lower() and "f3" in result.vehicle_name.lower():
                pole = load_target("spa_f3_pole")
                delta = result.lap_time - float(pole["lap_time_s"])
                note += f"  vs pole {pole['lap_time_label']} ({delta:+.1f} s)"
            if stats is not None:
                note += f"   RMSE {stats['rmse_mps'] * 3.6:.1f} km/h"
            plot_speed_correlation(
                result.profile["s"], result.profile["v"],
                ref=self._ref_trace, ax=ax, title=title, note=note,
            )
        self.corr_fig.tight_layout()
        self.corr_canvas.draw_idle()

    def _save_plots(self):
        if self._last_result is None or self._last_track is None:
            return
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        slug = (
            f"gui_{self._last_result.vehicle_name.split('(')[0].strip().replace(' ', '_').lower()}"
            f"_{self._last_result.mode}_{self._last_result.line_mode}"
            f"_{self._last_result.weather}"
        )
        speed_path = os.path.join(OUTPUT_DIR, f"{slug}_speedmap.png")
        tel_path = os.path.join(OUTPUT_DIR, f"{slug}_telemetry.png")
        self.speed_fig.savefig(speed_path, dpi=140)
        self.tel_fig.savefig(tel_path, dpi=140)
        extra = ""
        if self._corner_idx:
            inset_path = os.path.join(OUTPUT_DIR, f"{slug}_corner.png")
            self.inset_fig.savefig(inset_path, dpi=140)
            extra = f" and {inset_path}"
        corr_path = os.path.join(OUTPUT_DIR, f"{slug}_correlation.png")
        self.corr_fig.savefig(corr_path, dpi=140)
        extra = f"{extra} and {corr_path}"
        self.statusBar().showMessage(f"Saved {speed_path} and {tel_path}{extra}")


    def closeEvent(self, event):
        self.replay.stop()
        if self._hud is not None:
            self._hud.close()
            self._hud = None
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Vehicle Racing Optimizer")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
