import numpy as np
from dataclasses import replace

from src.track.track import Track
from src.vehicle.vehicle import Vehicle
from src.simulation.simulator import Simulator
from src.visualization.driver_hud import (
    driver_view_frame, format_delta, ghost_delta, project_from_car,
    sample_at_s, time_at_s,
)


def default_track():
    return Track.rounded_rectangle(width_m=400.0, height_m=200.0,
                                    corner_radii=(30.0, 20.0, 45.0, 25.0),
                                    track_width=12.0, ds=2.0)


def _lap():
    return Simulator(default_track(), Vehicle(), mode="attack").run()


def test_ghost_delta_vs_self_is_zero():
    result = _lap()
    s_mid = 0.5 * float(result.profile["s"][-1])
    assert abs(ghost_delta(result, result, s_mid)) < 1e-9
    assert abs(ghost_delta(result, result, float(result.profile["s"][0]))) < 1e-9


def test_slower_profile_is_behind_ghost():
    result = _lap()
    slow_profile = dict(result.profile)
    slow_profile["v"] = np.asarray(result.profile["v"], dtype=float) * 0.85
    slow = replace(result, profile=slow_profile)
    s_mid = 0.5 * float(result.profile["s"][-1])
    d = ghost_delta(slow, result, s_mid)
    assert d is not None
    assert d > 0.05
    assert time_at_s(slow, s_mid) > time_at_s(result, s_mid)


def test_sample_at_s_returns_finite_corner_loads_and_temp():
    result = _lap()
    s_mid = 0.5 * float(result.profile["s"][-1])
    samp = sample_at_s(result, s_mid)
    assert np.isfinite(samp["n_fl"])
    assert np.isfinite(samp["n_fr"])
    assert np.isfinite(samp["n_rl"])
    assert np.isfinite(samp["n_rr"])
    assert samp["n_fl"] >= 0.0
    assert np.isfinite(samp["t_front"])
    assert "u_front" in samp


def test_different_track_name_has_no_delta():
    result = _lap()
    other = replace(result, track_name="some other circuit")
    s_mid = 0.5 * float(result.profile["s"][-1])
    assert ghost_delta(result, other, s_mid) is None
    assert ghost_delta(result, None, s_mid) is None
    assert format_delta(None) == "—"
    assert format_delta(0.231).startswith("+")


def test_project_from_car_sees_ahead_not_behind():
    # Heading +x. A point 30 m ahead is on-screen; 10 m behind is not.
    u, v = project_from_car(
        [30.0, -10.0], [0.0, 0.0], [0.0, 0.0],
        0.0, 0.0, 0.0, heading=0.0,
    )
    assert np.isfinite(u[0]) and np.isfinite(v[0])
    assert v[0] < 0.0
    assert not np.isfinite(u[1])


def test_driver_right_is_positive_screen_u():
    # Heading +x; world −y is the driver's right and must land on +u.
    u, _v = project_from_car([30.0], [-5.0], [0.0], 0.0, 0.0, 0.0, heading=0.0)
    assert np.isfinite(u[0])
    assert u[0] > 0.0


def test_driver_view_has_a_finite_line_ahead():
    result = _lap()
    track = default_track()
    x0 = float(result.profile["x"][0])
    y0 = float(result.profile["y"][0])
    s0 = float(result.profile["s"][0])
    heading = float(np.arctan2(
        result.profile["y"][1] - y0, result.profile["x"][1] - x0,
    ))
    frame = driver_view_frame(track, result.profile, x0, y0, heading, s0)
    assert np.isfinite(frame["line_u"]).sum() > 10
    assert np.isfinite(frame["left_u"]).sum() > 10
    assert np.nanmin(frame["line_v"]) < 0.0
