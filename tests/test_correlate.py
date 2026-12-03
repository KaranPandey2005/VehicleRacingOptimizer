import os
import tempfile

import numpy as np

from app.session import SessionSpec, VEHICLE_DIR, run_session
from src.simulation.simulator import Simulator
from src.track.track import Track
from app.correlate import resolve_line_modes
from src.validation.correlate import (
    compare_speed,
    lap_fraction,
    lap_time_residual,
    load_speed_csv,
    load_target,
    speed_rmse,
)
from src.vehicle.vehicle import Vehicle
from src.weather.weather import Weather


def test_correlate_default_lines_are_centerline_and_optimized():
    assert resolve_line_modes(None) == ["centerline", "optimized"]
    assert resolve_line_modes(["shaped"]) == ["shaped"]
    assert resolve_line_modes(["optimized", "centerline"]) == ["optimized", "centerline"]
    assert resolve_line_modes(["centerline,optimized"]) == ["centerline", "optimized"]


def test_published_pole_is_the_2025_scalar_not_a_mu_target():
    t = load_target("spa_f3_pole")
    assert abs(t["lap_time_s"] - 124.253) < 1e-9
    assert "retune" in t["note"].lower() or "tire_mu" in t["note"]


def test_speed_rmse_of_a_profile_against_itself_is_zero():
    s = np.linspace(0.0, 4000.0, 80)
    v = 20.0 + 10.0 * np.sin(2 * np.pi * s / 4000.0)
    stats = compare_speed(s, v, s[::-1] + 12.0, v[::-1])
    assert stats["rmse_mps"] < 1e-9
    assert stats["max_abs_mps"] < 1e-9


def test_lap_fraction_is_independent_of_origin_and_length_scale():
    s = np.array([100.0, 200.0, 300.0, 500.0])
    frac = lap_fraction(s)
    assert np.isclose(frac[0], 0.0)
    assert np.isclose(frac[-1], 1.0)
    assert np.allclose(frac, np.array([0.0, 0.25, 0.50, 1.0]))


def test_load_speed_csv_accepts_kmh_header():
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("s_m,v_kmh\n0,36\n100,72\n")
        trace = load_speed_csv(path)
        assert np.allclose(trace["v"], [10.0, 20.0])
        assert speed_rmse(trace["s"], trace["v"], trace["s"], trace["v"]) < 1e-12
    finally:
        os.remove(path)


def test_hot_tire_start_is_t_opt_not_track_temp():
    w = Weather(track_temp_c=30.0, tire_start="hot")
    assert w.start_temp_c(95.0) == 95.0
    w2 = Weather(track_temp_c=30.0, tire_start="track")
    assert w2.start_temp_c(95.0) == 30.0


def test_simulator_hot_start_uses_t_opt_as_t0():
    """Scored T(s) starts at T0 (one wrap). Hot T0 is T_opt."""
    track = Track.rounded_rectangle(ds=2.0)
    vehicle = Vehicle()
    t_opt = Simulator(track, vehicle).thermal.t_opt_c
    cold = Simulator(track, vehicle, weather=Weather(tire_start="track")).run()
    hot = Simulator(track, vehicle, weather=Weather(tire_start="hot")).run()
    assert np.isclose(hot.telemetry["t0_c"], t_opt)
    assert np.isclose(cold.telemetry["t0_c"], 30.0)
    assert abs(hot.telemetry["t_front"][0] - t_opt) < 1.5
    assert abs(cold.telemetry["t_front"][0] - 30.0) < 1.5
    assert hot.telemetry["tire_start"] == "hot"
    assert hot.lap_time < cold.lap_time


def test_gui_session_hot_tires_flag_sets_t0_to_t_opt():
    path = os.path.join(VEHICLE_DIR, "subaru_brz.json")
    _, cold = run_session(SessionSpec(
        vehicle_path=path,
        track_key="Rounded rectangle",
        mode="attack",
        line_mode="centerline",
        weather="dry",
        hot_tires=False,
    ))
    _, hot = run_session(SessionSpec(
        vehicle_path=path,
        track_key="Rounded rectangle",
        mode="attack",
        line_mode="centerline",
        weather="dry",
        hot_tires=True,
    ))
    assert np.isclose(cold.telemetry["t0_c"], 30.0)
    assert hot.telemetry["t0_c"] > 70.0
    assert hot.lap_time < cold.lap_time
    assert cold.telemetry["standing_start"]
    assert not hot.telemetry["standing_start"]
    assert cold.profile["v"][0] < 0.5
    assert hot.profile["v"][0] > 5.0


def test_lap_time_residual_sign_is_sim_minus_published():
    r = lap_time_residual(164.10, 124.253)
    assert r["delta_s"] > 0.0
    assert r["frac_slower"] > 0.0
