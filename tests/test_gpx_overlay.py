import os
import tempfile
from datetime import datetime, timedelta, timezone

import numpy as np

from src.track.gpx import flying_lap_xy
from src.track.track import Track
from src.validation.correlate import compare_speed, load_gpx_overlay, load_speed_csv


_LAT0 = 40.7
_LON0 = -74.0


def _ellipse_xy(n=80, two_laps=False):
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    x = 80.0 * np.cos(t)
    y = 40.0 * np.sin(t)
    if two_laps:
        x = np.concatenate([x, x])
        y = np.concatenate([y, y])
    return x, y


def _xy_to_ll(x, y, lat0=_LAT0, lon0=_LON0):
    r = 6378137.0
    lat = lat0 + np.degrees(y / r)
    lon = lon0 + np.degrees(x / (r * np.cos(np.radians(lat0))))
    return lat, lon


def _iso_times(n, dt_s=1.0):
    t0 = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    return [
        (t0 + timedelta(seconds=dt_s * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for i in range(n)
    ]


def _write_gpx(path, lat, lon, times=None):
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gpx version="1.1" creator="test" '
        'xmlns="http://www.topografix.com/GPX/1/1">',
        "<trk><name>flyer</name><trkseg>",
    ]
    for i, (la, lo) in enumerate(zip(lat, lon)):
        extra = ""
        if times is not None:
            extra = f"<time>{times[i]}</time>"
        parts.append(f'<trkpt lat="{la:.8f}" lon="{lo:.8f}">{extra}</trkpt>')
    parts.extend(["</trkseg></trk>", "</gpx>"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def test_project_xy_to_s_hits_a_sample_and_a_lateral_offset():
    track = Track.rounded_rectangle(ds=2.0)
    i = 20
    s, dist = track.project_xy_to_s([track.x[i]], [track.y[i]])
    assert np.isclose(s[0], track.s[i], atol=0.6)
    assert dist[0] < 0.05
    nx, ny = -np.sin(track.heading[i]), np.cos(track.heading[i])
    s2, dist2 = track.project_xy_to_s(
        [track.x[i] + 3.0 * nx], [track.y[i] + 3.0 * ny],
    )
    assert np.isclose(s2[0], track.s[i], atol=1.0)
    assert np.isclose(dist2[0], 3.0, atol=0.15)


def test_gpx_overlay_projects_onto_the_map_not_a_new_track():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    times = _iso_times(len(lat), dt_s=1.0)
    with tempfile.TemporaryDirectory() as d:
        recon = os.path.join(d, "recon.gpx")
        flyer = os.path.join(d, "flyer.gpx")
        _write_gpx(recon, lat, lon)
        _write_gpx(flyer, lat, lon, times=times)
        track = Track.from_gpx(recon, width=12.0, ds=2.0)
        trace = load_gpx_overlay(track, flyer)
    assert trace["aligned"] == "geo"
    assert "logged" in trace["label"].lower()
    assert trace["s"].size == trace["v"].size
    assert trace["x"].size == trace["y"].size == trace["v"].size
    assert float(np.max(trace["s"])) <= track.length + 1e-6
    assert trace["mean_abs_n_m"] < 8.0
    assert 3.0 < float(np.mean(trace["v"])) < 8.0
    stats = compare_speed(trace["s"], trace["v"], trace["s"], trace["v"])
    assert stats["rmse_mps"] < 1e-9


def test_gpx_overlay_without_time_is_rejected():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        recon = os.path.join(d, "recon.gpx")
        flyer = os.path.join(d, "flyer.gpx")
        _write_gpx(recon, lat, lon)
        _write_gpx(flyer, lat, lon)
        track = Track.from_gpx(recon, width=12.0, ds=2.0)
        try:
            load_gpx_overlay(track, flyer)
        except ValueError as exc:
            msg = str(exc).lower()
            assert "time" in msg or "speed" in msg
            return
    raise AssertionError("expected ValueError without timestamps")


def test_gpx_overlay_picks_the_faster_of_two_laps():
    x, y = _ellipse_xy(two_laps=True)
    lat, lon = _xy_to_ll(x, y)
    n = lat.size
    half = n // 2
    t0 = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    times = []
    t = t0
    for i in range(n):
        times.append(t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z")
        t = t + timedelta(seconds=2.0 if i < half else 0.5)
    with tempfile.TemporaryDirectory() as d:
        recon = os.path.join(d, "recon.gpx")
        flyer = os.path.join(d, "flyer.gpx")
        _write_gpx(recon, lat[:half], lon[:half])
        _write_gpx(flyer, lat, lon, times=times)
        track = Track.from_gpx(recon, width=12.0, ds=2.0)
        trace = load_gpx_overlay(track, flyer)
    assert float(np.mean(trace["v"])) > 6.0


def test_gpx_overlay_on_factory_track_without_origin_is_rejected_or_snapped():
    """NYC ellipse GPS on the analytic rectangle is the wrong loop."""
    track = Track.rounded_rectangle(ds=2.0)
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    times = _iso_times(len(lat), dt_s=1.0)
    with tempfile.TemporaryDirectory() as d:
        flyer = os.path.join(d, "flyer.gpx")
        _write_gpx(flyer, lat, lon, times=times)
        try:
            load_gpx_overlay(track, flyer)
        except ValueError as exc:
            assert "map" in str(exc).lower() or "offset" in str(exc).lower()
            return
    raise AssertionError("expected a wrong-loop rejection")


def test_typed_width_clone_still_overlays():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    times = _iso_times(len(lat), dt_s=1.0)
    with tempfile.TemporaryDirectory() as d:
        recon = os.path.join(d, "recon.gpx")
        flyer = os.path.join(d, "flyer.gpx")
        _write_gpx(recon, lat, lon)
        _write_gpx(flyer, lat, lon, times=times)
        track = Track.from_gpx(recon, width=12.0, ds=2.0).with_width(8.0)
        trace = load_gpx_overlay(track, flyer)
    assert trace["aligned"] == "geo"
    assert track.geo_origin is not None
    assert trace["mean_abs_n_m"] < 8.0


def test_csv_overlay_still_loads():
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("s_m,v_mps\n0,10\n100,20\n")
        trace = load_speed_csv(path)
        assert np.allclose(trace["v"], [10.0, 20.0])
    finally:
        os.remove(path)


def test_gui_loads_gpx_overlay_onto_the_current_map(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.gui import MainWindow

    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    recon = tmp_path / "recon.gpx"
    flyer = tmp_path / "flyer.gpx"
    _write_gpx(str(recon), lat, lon)
    _write_gpx(str(flyer), lat, lon, times=_iso_times(len(lat), dt_s=1.0))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window._add_csv_track(str(recon))
    window._last_track = Track.from_gpx(str(recon), width=12.0, ds=2.0)
    assert window._load_overlay_file(str(flyer))
    assert window._ref_trace is not None
    assert window._ref_trace["aligned"] == "geo"
    assert window._ref_trace["v"].size >= 3
    assert window._ref_trace["x"].size == window._ref_trace["y"].size
    window.close()


def test_speed_map_draws_logged_gpx_xy():
    import matplotlib.pyplot as plt
    from src.visualization.track_plot import overlay_has_xy, plot_speed_map

    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    times = _iso_times(len(lat), dt_s=1.0)
    with tempfile.TemporaryDirectory() as d:
        recon = os.path.join(d, "recon.gpx")
        flyer = os.path.join(d, "flyer.gpx")
        _write_gpx(recon, lat, lon)
        _write_gpx(flyer, lat, lon, times=times)
        track = Track.from_gpx(recon, width=12.0, ds=2.0)
        trace = load_gpx_overlay(track, flyer)

    class _Result:
        vehicle_name = "test"
        mode = "attack"
        weather = "dry"
        lap_time = 50.0
        profile = {
            "x": track.x,
            "y": track.y,
            "v": np.full_like(track.s, 20.0),
        }

    assert overlay_has_xy(trace)
    assert not overlay_has_xy({"s": [0, 1], "v": [1, 2]})
    fig, ax = plt.subplots()
    plot_speed_map(track, _Result(), ax=ax, overlay=trace)
    labels = " ".join(ln.get_label() or "" for ln in ax.get_lines())
    assert "logged" in labels.lower() or "gpx" in labels.lower()
    plt.close(fig)


def test_flying_lap_xy_is_not_a_track():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    times = _iso_times(len(lat), dt_s=1.0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "flyer.gpx")
        _write_gpx(path, lat, lon, times=times)
        xx, yy, v, meta = flying_lap_xy(path, geo_origin=(_LAT0, _LON0))
    assert xx.size == v.size
    assert meta["aligned"] == "geo"
    assert float(np.mean(v)) > 0.0
