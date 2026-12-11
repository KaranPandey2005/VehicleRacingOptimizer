import os
import tempfile
import numpy as np

from app.session import SessionSpec, VEHICLE_DIR, get_track, load_gpx, run_session
from src.track.gpx import first_closed_lap, gpx_polyline, ll_to_local_meters
from src.track.track import Track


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


def _write_gpx(path, lat, lon, ele=None, kind="trkpt"):
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gpx version="1.1" creator="test" '
        'xmlns="http://www.topografix.com/GPX/1/1">',
        "<trk><name>loop</name><trkseg>" if kind == "trkpt" else "<rte>",
    ]
    tag = kind
    parent_close = "</trkseg></trk>" if kind == "trkpt" else "</rte>"
    for i, (la, lo) in enumerate(zip(lat, lon)):
        extra = ""
        if ele is not None:
            extra = f"<ele>{float(ele[i]):.2f}</ele>"
        parts.append(f'<{tag} lat="{la:.8f}" lon="{lo:.8f}">{extra}</{tag}>')
    parts.append(parent_close)
    parts.append("</gpx>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def test_with_width_keeps_geo_origin():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "loop.gpx")
        _write_gpx(path, lat, lon)
        track = load_gpx(path)
        wide = track.with_width(8.0)
    assert track.geo_origin is not None
    assert wide.geo_origin == track.geo_origin


def test_gpx_ellipse_closes_in_meters_not_degrees():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "loop.gpx")
        _write_gpx(path, lat, lon, ele=np.full_like(x, 12.0))
        track = load_gpx(path)
    assert track.is_closed(tol=3.0)
    assert 350.0 < track.length < 450.0
    assert abs(track.width - 12.0) < 1e-9
    assert track.name == "loop"
    assert float(np.max(np.abs(track.sin_phi))) < 1e-12
    assert float(np.mean(track.z)) > 5.0


def test_gpx_typed_width_and_phi_zero():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "loop.gpx")
        _write_gpx(path, lat, lon)
        auto = load_gpx(path)
        typed = load_gpx(path, width=8.0)
    assert abs(auto.width - 12.0) < 1e-9
    assert abs(typed.width - 8.0) < 1e-9
    i = 4
    dist = np.hypot(typed.left_x[i] - typed.x[i], typed.left_y[i] - typed.y[i])
    assert np.isclose(dist, 4.0, atol=1e-6)
    assert float(np.max(np.abs(typed.phi))) < 1e-12


def test_gpx_route_points_also_load():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "loop.gpx")
        _write_gpx(path, lat, lon, kind="rtept")
        track = load_gpx(path)
    assert 350.0 < track.length < 450.0


def test_two_laps_keeps_the_first_loop():
    x, y = _ellipse_xy(two_laps=True)
    x1, y1, _ = first_closed_lap(x, y)
    assert x1.size < x.size
    assert 70 <= x1.size <= 82
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "two.gpx")
        _write_gpx(path, lat, lon)
        track = load_gpx(path)
    assert 350.0 < track.length < 450.0


def test_ll_roundtrip_meters():
    x = np.array([0.0, 80.0, 80.0, 0.0])
    y = np.array([0.0, 0.0, 40.0, 40.0])
    lat, lon = _xy_to_ll(x, y)
    xr, yr = ll_to_local_meters(lat, lon, lat0=_LAT0, lon0=_LON0)
    assert np.allclose(xr, x, atol=0.05)
    assert np.allclose(yr, y, atol=0.05)


def test_missing_gpx_raises():
    try:
        load_gpx("/no/such/recon.gpx")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_nmea_is_rejected():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "nmea.gpx")
        with open(path, "w", encoding="utf-8") as f:
            f.write("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47\n")
        try:
            load_gpx(path)
        except ValueError as exc:
            assert "NMEA" in str(exc) or "GPX" in str(exc)
            return
    raise AssertionError("expected ValueError for NMEA")


def test_get_track_gpx_cache_and_width():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "loop.gpx")
        _write_gpx(path, lat, lon)
        a = get_track("ignored", track_csv=path)
        b = get_track("ignored", track_csv=path)
        c = get_track("ignored", track_csv=path, track_width=8.0)
    assert a is b
    assert abs(a.width - 12.0) < 1e-9
    assert abs(c.width - 8.0) < 1e-9
    assert a is not c


def test_gui_session_runs_imported_gpx_centerline():
    path_car = os.path.join(VEHICLE_DIR, "subaru_brz.json")
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        gpx = os.path.join(d, "loop.gpx")
        _write_gpx(gpx, lat, lon)
        track, result = run_session(SessionSpec(
            vehicle_path=path_car,
            track_key="ignored",
            mode="attack",
            line_mode="centerline",
            weather="dry",
            hot_tires=True,
            track_csv=gpx,
            track_width=8.0,
        ))
    assert track.name == "loop"
    assert abs(track.width - 8.0) < 1e-9
    assert result.lap_time > 0
    assert np.all(np.isfinite(result.profile["v"]))
    assert float(np.max(np.abs(track.sin_phi))) < 1e-12


def test_gpx_polyline_matches_from_gpx():
    x, y = _ellipse_xy()
    lat, lon = _xy_to_ll(x, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "loop.gpx")
        _write_gpx(path, lat, lon)
        px, py, pz, origin = gpx_polyline(path)
        track = Track.from_gpx(path, width=12.0, ds=2.0)
    assert px.size >= 3
    assert pz is None
    assert origin[0] > 40.0
    assert track.geo_origin is not None
    assert track.is_closed(tol=3.0)
