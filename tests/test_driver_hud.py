import numpy as np
from dataclasses import replace

from src.track.track import Track
from src.vehicle.vehicle import Vehicle
from src.simulation.simulator import Simulator
from src.visualization.driver_hud import (
    format_delta, ghost_delta, sample_at_s, time_at_s,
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
