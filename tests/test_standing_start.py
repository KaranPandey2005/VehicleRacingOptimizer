import os
import numpy as np

from app.session import TRACK_FACTORIES, VEHICLE_DIR, get_track, vehicle_files
from src.simulation.simulator import Simulator
from src.track.track import Track
from src.vehicle.vehicle import Vehicle
from src.vehicle.tires import TireModel
from src.weather.weather import Weather


def test_standing_start_is_rest_at_the_line_and_slower_than_flying():
    track = Track.rounded_rectangle(ds=2.0)
    vehicle = Vehicle()
    tire = TireModel.from_vehicle(vehicle)
    wx = Weather(tire_start="track")
    fly = Simulator(
        track, vehicle, tire, mode="attack", weather=wx, standing_start=False,
    ).run()
    stand = Simulator(
        track, vehicle, tire, mode="attack", weather=wx, standing_start=True,
    ).run()
    assert stand.profile["v"][0] < 0.5
    assert fly.profile["v"][0] > 5.0
    assert stand.lap_time > fly.lap_time + 0.2
    assert stand.telemetry["standing_start"]
    assert not fly.telemetry["standing_start"]
    assert np.isclose(stand.telemetry["t0_c"], 30.0)


def test_standing_replay_does_not_sit_on_the_line():
    """v[0]=0 must not be played back as 0.1 m/s (~10 s for 2 m)."""
    from src.optimization.lap_time import compute_lap_time
    from src.visualization.lap_replay import node_times, interpolate_playback

    track = Track.rounded_rectangle(ds=2.0)
    stand = Simulator(track, Vehicle(), mode="attack", standing_start=True).run()
    t, lap = node_times(stand.profile)
    assert np.isclose(lap, compute_lap_time(stand.profile), atol=1e-6)
    assert t[1] < 2.0
    st = interpolate_playback(stand.profile, 3.0)
    assert st["s"] > 5.0
    assert st["v_kmh"] > 10.0


def test_standing_peak_braking_is_not_a_wrap_to_rest():
    """Rolling v[-1] onto v[0]=0 invented ~30 g at the line."""
    track = Track.rounded_rectangle(ds=2.0)
    vehicle = Vehicle.from_json(os.path.join(VEHICLE_DIR, "fia_f3.json"))
    stand = Simulator(
        track, vehicle, mode="attack", line_mode="centerline", standing_start=True,
    ).run()
    fly = Simulator(
        track, vehicle, mode="attack", line_mode="centerline", standing_start=False,
    ).run()
    assert stand.telemetry["peak_lon_decel_g"] < 8.0
    assert stand.telemetry["peak_lon_decel_g"] < fly.telemetry["peak_lon_decel_g"] + 1.5


def test_cli_default_stays_a_flying_lap():
    track = Track.rounded_rectangle(ds=2.0)
    result = Simulator(track, Vehicle(), mode="attack").run()
    assert not result.telemetry["standing_start"]
    assert result.profile["v"][0] > 5.0


def test_standing_start_every_gui_track_and_car():
    """Grid launch is a Simulator flag, not a per-circuit special case."""
    for track_key in TRACK_FACTORIES:
        track = get_track(track_key)
        for _name, path in vehicle_files():
            vehicle = Vehicle.from_json(path)
            stand = Simulator(
                track, vehicle, mode="attack", standing_start=True,
            ).run()
            fly = Simulator(
                track, vehicle, mode="attack", standing_start=False,
            ).run()
            assert stand.profile["v"][0] < 0.5, (track_key, vehicle.name)
            assert np.isfinite(stand.lap_time)
            assert stand.lap_time > fly.lap_time + 0.05, (track_key, vehicle.name)
            assert stand.telemetry["standing_start"]
            assert not fly.telemetry["standing_start"]
