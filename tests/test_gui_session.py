import os
import numpy as np
from app.session import (
    SessionSpec, VEHICLE_DIR, get_track, load_centerline_csv, run_session,
    slow_run_warning, vehicle_files,
)


def test_vehicle_files_include_the_three_demo_cars():
    names = [name for name, _path in vehicle_files()]
    blob = " ".join(names).lower()
    assert "brz" in blob
    assert "fit" in blob
    assert "f3" in blob


def test_gui_session_centerline_lap_is_finite():
    path = os.path.join(VEHICLE_DIR, "subaru_brz.json")
    track, result = run_session(SessionSpec(
        vehicle_path=path,
        track_key="Rounded rectangle",
        mode="attack",
        line_mode="centerline",
        weather="dry",
    ))
    assert track.name
    assert result.lap_time > 0
    assert result.line_mode == "centerline"
    assert result.weather == "dry"
    assert result.n_laps == 1
    assert len(result.lap_times) == 1


def test_gui_session_n_laps_stint():
    path = os.path.join(VEHICLE_DIR, "subaru_brz.json")
    _, result = run_session(SessionSpec(
        vehicle_path=path,
        track_key="Rounded rectangle",
        mode="attack",
        line_mode="centerline",
        weather="dry",
        hot_tires=True,
        n_laps=2,
    ))
    assert result.n_laps == 2
    assert len(result.lap_times) == 2
    assert result.telemetry["wear_index"] > 0.0


def test_spa_optimized_warns():
    msg = slow_run_warning("Spa-Francorchamps", "optimized")
    assert "greedy" in msg.lower()
    assert slow_run_warning("Rounded rectangle", "centerline") == ""
    csv_msg = slow_run_warning("loop.csv", "optimized", track_csv="/tmp/loop.csv")
    assert "imported" in csv_msg.lower() or "csv" in csv_msg.lower()
    gpx_msg = slow_run_warning("loop.gpx", "optimized", track_csv="/tmp/loop.gpx")
    assert "gpx" in gpx_msg.lower() or "imported" in gpx_msg.lower()


def test_gui_laps_spin_defaults_to_one():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.gui import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.laps_spin.value() == 1
    assert window._spec().n_laps == 1
    window.laps_spin.setValue(5)
    assert window._spec().n_laps == 5
    assert not window._spec().out_lap
    window.out_lap.setChecked(True)
    spec = window._spec()
    assert spec.out_lap
    assert spec.hot_tires
    assert not window.hot_tires.isEnabled()
    assert spec.track_csv == ""
    window.close()


def test_get_track_caches():
    a = get_track("Rounded rectangle")
    b = get_track("Rounded rectangle")
    assert a is b


def test_gui_load_csv_selects_custom_track(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.gui import MainWindow

    t = np.linspace(0.0, 2.0 * np.pi, 80, endpoint=False)
    csv = tmp_path / "loop.csv"
    np.savetxt(
        csv,
        np.column_stack([80.0 * np.cos(t), 40.0 * np.sin(t)]),
        delimiter=",",
        header="x_m,y_m",
        comments="# ",
    )
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window._add_csv_track(str(csv))
    spec = window._spec()
    assert spec.track_csv.endswith("loop.csv")
    assert window.track_box.currentText() == "loop.csv"
    window.close()


def test_gui_width_spin_enabled_only_for_csv(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.gui import MainWindow

    t = np.linspace(0.0, 2.0 * np.pi, 80, endpoint=False)
    csv = tmp_path / "loop.csv"
    np.savetxt(
        csv,
        np.column_stack([80.0 * np.cos(t), 40.0 * np.sin(t)]),
        delimiter=",",
        header="x_m,y_m",
        comments="# ",
    )
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert not window.width_spin.isEnabled()
    assert window._spec().track_width is None
    assert window._add_csv_track(str(csv))
    assert window.width_spin.isEnabled()
    assert abs(window.width_spin.value() - 12.0) < 1e-6
    assert abs(window._spec().track_width - 12.0) < 1e-6
    window.width_spin.setValue(8.0)
    spec = window._spec()
    assert abs(spec.track_width - 8.0) < 1e-6
    window.track_box.setCurrentIndex(0)
    assert not window.width_spin.isEnabled()
    assert window._spec().track_width is None
    window.close()


def test_gui_load_gpx_selects_custom_track(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.gui import MainWindow

    r = 6378137.0
    lat0, lon0 = 40.7, -74.0
    t = np.linspace(0.0, 2.0 * np.pi, 80, endpoint=False)
    x, y = 80.0 * np.cos(t), 40.0 * np.sin(t)
    lat = lat0 + np.degrees(y / r)
    lon = lon0 + np.degrees(x / (r * np.cos(np.radians(lat0))))
    gpx = tmp_path / "loop.gpx"
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">',
        "<trk><trkseg>",
    ]
    for la, lo in zip(lat, lon):
        lines.append(f'<trkpt lat="{la:.8f}" lon="{lo:.8f}"></trkpt>')
    lines.extend(["</trkseg></trk>", "</gpx>"])
    gpx.write_text("\n".join(lines), encoding="utf-8")

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.load_gpx_btn is not None
    assert window._add_csv_track(str(gpx))
    spec = window._spec()
    assert spec.track_csv.endswith("loop.gpx")
    assert window.track_box.currentText() == "loop.gpx"
    assert window.width_spin.isEnabled()
    assert abs(window.width_spin.value() - 12.0) < 1e-6
    window.width_spin.setValue(8.0)
    assert abs(window._spec().track_width - 8.0) < 1e-6
    window.close()

