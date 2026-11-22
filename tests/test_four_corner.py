import numpy as np

from src.physics.dynamics import (
    G, axle_loads, axle_peaks, corner_loads, corner_speed_limit,
)
from src.vehicle.tires import TireModel
from src.vehicle.vehicle import Vehicle


def _flat(**overrides):
    defaults = dict(
        mass=1200.0, downforce_coefficient=0.0, drag_coefficient=0.0,
        frontal_area=2.0, tire_mu=1.2, top_speed=100.0, track_width=1.5,
        cg_height=0.50, weight_dist_front=0.50, roll_stiffness_front=0.5,
    )
    defaults.update(overrides)
    return Vehicle(**defaults)


def test_lambda_zero_corner_speed_still_matches_sqrt_mu_g_r():
    vehicle = _flat()
    tire = TireModel(mu=1.2, load_sensitivity=0.0)
    radius = 50.0
    v = corner_speed_limit(1.0 / radius, vehicle, tire)
    assert np.isclose(v, np.sqrt(1.2 * G * radius), rtol=1e-6)


def test_lambda_zero_axle_peaks_ignore_lateral_transfer():
    vehicle = _flat()
    tire = TireModel(mu=1.2, load_sensitivity=0.0)
    v, k = 25.0, 1.0 / 40.0
    dx_f, dy_f, dx_r, dy_r, n_f, n_r = axle_peaks(
        vehicle, tire, v, curvature=k,
    )
    n_f0, n_r0 = axle_loads(vehicle, v, curvature=k)
    assert np.isclose(n_f, n_f0)
    assert np.isclose(n_r, n_r0)
    assert np.isclose(dy_f, tire.effective_mu() * n_f0)
    assert np.isclose(dy_r, tire.effective_mu() * n_r0)
    assert np.isclose(dx_f, tire.effective_mu_x() * n_f0)


def test_load_sensitivity_slows_the_corner_vs_even_load():
    tire = TireModel(mu=1.2, load_sensitivity=0.2)
    k = 1.0 / 40.0
    tight = _flat(track_width=1.5)
    even = _flat(track_width=1.0e6)
    v_even = corner_speed_limit(k, even, tire)
    v_tight = corner_speed_limit(k, tight, tire)
    assert v_even > v_tight + 0.2


def test_positive_ay_loads_the_right():
    vehicle = _flat()
    n_fl, n_fr, n_rl, n_rr = corner_loads(
        vehicle, v=20.0, curvature=1.0 / 40.0,
    )
    assert n_fr > n_fl
    assert n_rr > n_rl
    n_f, n_r = axle_loads(vehicle, 20.0, curvature=1.0 / 40.0)
    assert np.isclose(n_fl + n_fr, n_f)
    assert np.isclose(n_rl + n_rr, n_r)


def test_inner_clips_at_zero_and_conserves_axle_load():
    vehicle = _flat(track_width=1.2, cg_height=0.70)
    v, k = 40.0, 1.0 / 20.0
    n_fl, n_fr, n_rl, n_rr = corner_loads(vehicle, v, curvature=k)
    n_f, n_r = axle_loads(vehicle, v, curvature=k)
    assert n_fl == 0.0
    assert n_rl == 0.0
    assert n_fr > 0.0
    assert np.isclose(n_fl + n_fr, n_f)
    assert np.isclose(n_rl + n_rr, n_r)
    assert min(n_fl, n_fr, n_rl, n_rr) >= 0.0


def test_front_roll_stiffness_slows_a_light_front():
    """Cop on the rear already saturates the front; χ=1 dumps transfer there too."""
    tire = TireModel(mu=1.2, load_sensitivity=0.2)
    k = 1.0 / 50.0
    kwargs = dict(
        mass=1200.0, weight_dist_front=0.50, downforce_coefficient=3.0,
        frontal_area=2.0, drag_coefficient=0.0, tire_mu=1.2, top_speed=100.0,
        track_width=1.7, cg_height=0.45, center_of_pressure=0.10,
    )
    front = Vehicle(roll_stiffness_front=1.0, **kwargs)
    rear = Vehicle(roll_stiffness_front=0.0, **kwargs)
    assert corner_speed_limit(k, rear, tire) > corner_speed_limit(k, front, tire) + 0.1


def test_camber_scale_reduces_peak_and_defaults_do_not():
    vehicle = _flat()
    n = 4000.0
    base = TireModel(mu=1.2, load_sensitivity=0.0)
    cambered = TireModel(
        mu=1.2, load_sensitivity=0.0,
        camber_static_deg=-3.0, camber_sensitivity=0.05,
    )
    assert base.peak_scale() == 1.0
    assert np.isclose(cambered.peak_scale(), 1.0 - 0.05 * 3.0)
    assert cambered.max_force(n) < base.max_force(n)
    k = 1.0 / 50.0
    assert corner_speed_limit(k, vehicle, cambered) < corner_speed_limit(
        k, vehicle, base,
    )


def test_pressure_scale_is_identity_when_omitted_or_k_zero():
    omitted = TireModel(mu=1.2)
    zero_k = TireModel(mu=1.2, pressure_kpa=180.0, pressure_sensitivity=0.0)
    boosted = TireModel(mu=1.2, pressure_kpa=180.0, pressure_sensitivity=0.2)
    assert omitted.peak_scale() == 1.0
    assert zero_k.peak_scale() == 1.0
    assert boosted.peak_scale() > 1.0
    n = 4000.0
    assert boosted.max_force(n) > omitted.max_force(n)
