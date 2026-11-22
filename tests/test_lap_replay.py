import numpy as np
from src.track.track import Track
from src.vehicle.vehicle import Vehicle
from src.simulation.simulator import Simulator
from src.optimization.lap_time import compute_lap_time
from src.visualization.lap_replay import (
    interpolate_playback, playback_clock, sector_layout, sector_times,
)


def test_spa_has_three_named_fia_style_sectors():
    track = Track.spa_francorchamps()
    secs = sector_layout(track)
    assert len(secs) == 3
    assert "Combes" in secs[0]["name"]
    assert "Stavelot" in secs[1]["name"]
    assert secs[0]["s1"] == secs[1]["s0"]
    assert secs[2]["s1"] == track.length


def test_rectangle_and_chicane_get_four_created_sectors():
    rect = Track.rounded_rectangle(ds=2.0)
    chi = Track.chicane_circuit(ds=2.0)
    assert len(sector_layout(rect)) == 4
    assert len(sector_layout(chi)) == 4
    assert [s["name"] for s in sector_layout(rect)] == ["S1", "S2", "S3", "S4"]


def test_sector_times_sum_to_lap_time():
    track = Track.rounded_rectangle(
        width_m=400.0, height_m=200.0,
        corner_radii=(30.0, 20.0, 45.0, 25.0),
        track_width=12.0, ds=2.0,
    )
    result = Simulator(track, Vehicle(), mode="attack").run()
    secs = sector_layout(track, length=float(np.sum(result.profile["ds"])))
    times, lap = sector_times(result.profile, secs)
    assert len(times) == 4
    assert np.isclose(sum(times), lap, rtol=1e-9, atol=1e-9)
    assert np.isclose(lap, compute_lap_time(result.profile), rtol=1e-9, atol=1e-6)
    assert all(t > 0.05 for t in times)


def test_playback_follows_speed_profile_and_clock():
    track = Track.rounded_rectangle(
        width_m=400.0, height_m=200.0,
        corner_radii=(30.0, 20.0, 45.0, 25.0),
        track_width=12.0, ds=2.0,
    )
    result = Simulator(track, Vehicle(), mode="attack").run()
    secs = sector_layout(track, length=float(np.sum(result.profile["ds"])))
    times, lap = sector_times(result.profile, secs)
    start = interpolate_playback(result.profile, 0.0)
    assert np.isclose(start["x"], result.profile["x"][0], atol=1e-6)
    assert start["v_kmh"] > 0.0
    mid = interpolate_playback(result.profile, 0.5 * lap)
    assert 0.0 < mid["s"] < float(np.max(result.profile["s"]))
    shown, tq = playback_clock(secs, times, times[0] * 0.5, lap)
    assert shown[0] is not None and shown[0] < times[0]
    assert shown[1] is None
    assert np.isclose(tq, times[0] * 0.5)
    done, _ = playback_clock(secs, times, lap, lap)
    assert np.allclose(done, times)


def test_playback_is_deterministic():
    track = Track.rounded_rectangle(ds=2.0)
    result = Simulator(track, Vehicle(), mode="attack").run()
    a = interpolate_playback(result.profile, 3.0)
    b = interpolate_playback(result.profile, 3.0)
    assert a == b
