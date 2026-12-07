import os
import tempfile
import numpy as np

from app.session import SessionSpec, VEHICLE_DIR, get_track, load_centerline_csv, run_session
from src.track.track import Track


def _ellipse_csv(path, n=80):
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    x = 80.0 * np.cos(t)
    y = 40.0 * np.sin(t)
    w = np.full_like(x, 6.0)
    np.savetxt(
        path,
        np.column_stack([x, y, w, w]),
        delimiter=",",
        header="x_m,y_m,w_tr_right_m,w_tr_left_m",
        comments="# ",
    )


def test_load_centerline_csv_reads_width_and_closes():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "loop.csv")
        _ellipse_csv(path)
        track = load_centerline_csv(path)
    assert track.is_closed(tol=3.0)
    assert 350.0 < track.length < 450.0
    assert abs(track.width - 12.0) < 0.2
    assert track.name == "loop"
    assert float(np.max(np.abs(track.sin_phi))) < 1e-12


def test_missing_csv_raises():
    try:
        load_centerline_csv("/no/such/centerline.csv")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_gui_session_runs_imported_csv_centerline():
    path_car = os.path.join(VEHICLE_DIR, "subaru_brz.json")
    with tempfile.TemporaryDirectory() as d:
        csv = os.path.join(d, "loop.csv")
        _ellipse_csv(csv)
        track, result = run_session(SessionSpec(
            vehicle_path=path_car,
            track_key="ignored",
            mode="attack",
            line_mode="centerline",
            weather="dry",
            hot_tires=True,
            track_csv=csv,
        ))
    assert track.name == "loop"
    assert result.lap_time > 0
    assert result.line_mode == "centerline"
    assert np.all(np.isfinite(result.profile["v"]))


def test_gui_session_optimized_on_imported_csv_is_finite():
    path_car = os.path.join(VEHICLE_DIR, "subaru_brz.json")
    with tempfile.TemporaryDirectory() as d:
        csv = os.path.join(d, "loop.csv")
        _ellipse_csv(csv)
        track, result = run_session(SessionSpec(
            vehicle_path=path_car,
            track_key="ignored",
            mode="attack",
            line_mode="optimized",
            weather="dry",
            hot_tires=True,
            track_csv=csv,
        ))
    assert track.name == "loop"
    assert result.lap_time > 0
    assert result.line_mode == "optimized"
    assert np.all(np.isfinite(result.profile["v"]))


def test_csv_track_is_cached():
    with tempfile.TemporaryDirectory() as d:
        csv = os.path.join(d, "loop.csv")
        _ellipse_csv(csv)
        a = get_track("ignored", track_csv=csv)
        b = get_track("ignored", track_csv=csv)
    assert a is b


def test_spa_csv_file_loads_like_a_custom_track():
    spa = os.path.join(
        os.path.dirname(__file__), "..", "data", "tracks", "spa.csv",
    )
    track = load_centerline_csv(os.path.abspath(spa))
    assert track.is_closed(tol=2.0)
    assert 6500.0 < track.length < 7500.0
    factory = Track.spa_francorchamps()
    assert abs(track.length - factory.length) < 50.0
