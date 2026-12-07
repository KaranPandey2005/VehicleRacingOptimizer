import os
import numpy as np

from app.session import SessionSpec, VEHICLE_DIR, run_session
from src.simulation.simulator import OUTLAP_U_MAX, Simulator
from src.track.track import Track
from src.vehicle.vehicle import Vehicle
from src.vehicle.thermal import ThermalModel
from src.weather.weather import Weather


def default_track():
    return Track.rounded_rectangle(width_m=400.0, height_m=200.0,
                                    corner_radii=(30.0, 20.0, 45.0, 25.0),
                                    track_width=12.0, ds=2.0)


def test_blankets_alias_is_t_opt():
    w = Weather(track_temp_c=30.0, tire_start="blankets")
    assert w.start_temp_c(80.0) == 80.0
    assert Weather(tire_start="hot").start_temp_c(80.0) == 80.0


def test_out_lap_is_slower_prep_then_flying_timed():
    track = default_track()
    vehicle = Vehicle()
    weather = Weather(tire_start="blankets")
    r = Simulator(
        track, vehicle, mode="attack", weather=weather, out_lap=True,
    ).run()
    t_opt = ThermalModel.from_vehicle(vehicle).t_opt_c
    assert r.n_laps == 2
    assert len(r.lap_times) == 2
    assert r.telemetry["out_lap"]
    assert r.telemetry["out_lap_u_max"] == OUTLAP_U_MAX
    assert r.lap_times[0] > r.lap_times[1] + 0.5
    assert np.isclose(r.lap_time, r.lap_times[1])
    assert np.isclose(r.telemetry["out_lap_time"], r.lap_times[0])
    assert np.isclose(r.telemetry["t0_c"], t_opt)
    assert r.telemetry["tire_start"] == "blankets"
    assert not r.telemetry["standing_start"]
    assert r.profile["v"][0] > 5.0
    assert r.telemetry["wear_index"] > 0.0
    assert "out-lap" in r.summary()


def test_out_lap_n_laps_one_becomes_two():
    track = default_track()
    a = Simulator(track, Vehicle(), mode="attack", n_laps=1).run()
    b = Simulator(track, Vehicle(), mode="attack", n_laps=1, out_lap=True).run()
    assert a.n_laps == 1
    assert b.n_laps == 2
    assert not a.telemetry["out_lap"]


def test_out_lap_is_not_a_standing_start():
    track = default_track()
    r = Simulator(
        track, Vehicle(), mode="attack",
        weather=Weather(tire_start="track"),
        standing_start=True, out_lap=True,
    ).run()
    assert not r.telemetry["standing_start"]
    assert r.profile["v"][0] > 5.0


def test_out_lap_is_deterministic():
    track = default_track()
    vehicle = Vehicle()
    weather = Weather(tire_start="blankets")
    a = Simulator(track, vehicle, mode="attack", weather=weather, out_lap=True).run()
    b = Simulator(track, vehicle, mode="attack", weather=weather, out_lap=True).run()
    assert np.allclose(a.lap_times, b.lap_times)
    assert np.isclose(a.telemetry["wear_index"], b.telemetry["wear_index"])


def test_gui_session_out_lap_uses_blankets_not_grid():
    path = os.path.join(VEHICLE_DIR, "subaru_brz.json")
    _, result = run_session(SessionSpec(
        vehicle_path=path,
        track_key="Rounded rectangle",
        mode="attack",
        line_mode="centerline",
        weather="dry",
        hot_tires=False,
        n_laps=1,
        out_lap=True,
    ))
    assert result.n_laps == 2
    assert result.telemetry["tire_start"] == "blankets"
    assert result.telemetry["t0_c"] > 70.0
    assert not result.telemetry["standing_start"]
    assert result.profile["v"][0] > 5.0
    assert result.lap_times[0] > result.lap_times[1]
