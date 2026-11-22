"""
Core longitudinal/lateral dynamics limits used by the racing-line speed solver.

Phase 10a: front/rear normal loads (static + aero + long transfer) and
drivetrain-specific drive force from the torque curve.

Phase 10b: Pacejka peaks D_x, D_y on a bicycle. Lateral demand is split by
lever arms (yaw-moment balance), not by instantaneous load. Combined slip
is an ellipse so leftover drive/brake can use D_x ≠ D_y.

Four-corner QSS (not a 3D carcass): each axle N is split inner/outer by
quasi-static roll transfer. Camber/inflation scale D (defaults 1).

    N_f, N_r  = static split * cos(θ)cos(φ) + m v² κ_v + m v² κ sin(φ)
                + Cop*downforce ± m a_x h / L
    ay        = v² κ − g sin φ
    ΔN        = m ay h / t          (ay > 0 loads the right)
    ΔN_f      = χ ΔN,  ΔN_r = (1−χ) ΔN
    D_y,i     = u_max * μ_y(N_i) * N_i * peak_scale
    D_x,i     = u_max * μ_x(N_i) * N_i * peak_scale
    F_y,f     = (b/L) * m v^2 |kappa|   (bicycle yaw; not load-proportional)
    leftover  = sum of per-corner D_x * sqrt(1 - (F_y / D_y)^2)

Drive uses only the driven axle(s). Brakes use brake_bias_front vs leftover.
Open-diff (inner wheelspin) is not modeled — leftover is the sum of corners.

On a grade, the corner cap is combined slip at a_path = 0 (Fx = drag + mg sin θ),
not pure lateral. Bank: Fy = m v² κ − m g sin φ (signed). Flat-road lambda = 0,
no aero, φ = 0, and identity camber/pressure still matches v = sqrt(mu g r).
"""

import numpy as np
from src.vehicle.aero import drag_force, downforce, RHO_AIR_SEA_LEVEL
from src.vehicle.bicycle import lever_arms, lateral_axle_forces, split_longitudinal_force
from src.vehicle.powertrain import max_engine_drive_force
from src.vehicle.tires import combined_slip_fx, combined_slip_fy

G = 9.81  # m/s^2


def _as_like(value, like):
    arr = np.asarray(value, dtype=float)
    if isinstance(like, np.ndarray) and like.ndim > 0:
        return np.broadcast_to(arr, like.shape)
    return float(arr.reshape(-1)[0])


def _broadcast_grade(cos_theta, kappa_v, like):
    return _as_like(cos_theta, like), _as_like(kappa_v, like)


def _cos_phi(sin_phi, like):
    s = _as_like(sin_phi, like)
    c = np.sqrt(np.maximum(1.0 - np.asarray(s, dtype=float) ** 2, 0.0))
    if isinstance(like, np.ndarray) and like.ndim > 0:
        return np.broadcast_to(np.asarray(c, dtype=float), like.shape)
    return float(np.asarray(c).reshape(-1)[0])


def normal_load(vehicle, v, rho=RHO_AIR_SEA_LEVEL, cos_theta=1.0, kappa_v=0.0,
                sin_phi=0.0, curvature=0.0):
    """Total vertical load (N): mg cos(θ)cos(φ) + aero + m v² κ_v + m v² κ sin(φ)."""
    like = v
    cos_theta, kappa_v = _broadcast_grade(cos_theta, kappa_v, like)
    sin_phi = _as_like(sin_phi, like)
    curvature = _as_like(curvature, like)
    cos_phi = _cos_phi(sin_phi, like)
    return (vehicle.mass * G * cos_theta * cos_phi
            + downforce(vehicle, v, rho=rho)
            + vehicle.mass * v * v * kappa_v
            + vehicle.mass * v * v * curvature * sin_phi)


def reference_load(vehicle):
    """Static weight used as total N_ref (N)."""
    return vehicle.mass * G


def static_axle_refs(vehicle):
    w = float(np.clip(vehicle.weight_dist_front, 0.05, 0.95))
    n = vehicle.mass * G
    return w * n, (1.0 - w) * n


def axle_loads(vehicle, v, a_lon=0.0, rho=RHO_AIR_SEA_LEVEL,
               cos_theta=1.0, kappa_v=0.0, sin_phi=0.0, curvature=0.0):
    """
    Front and rear normal loads (N).

    a_lon > 0 is acceleration (load to the rear). a_lon < 0 is braking.
    Grade: N uses mg cos(θ)cos(φ) plus m v² κ_v and m v² κ sin(φ) split
    like static weight. Path gravity g sin(θ) is not a tire force — QSS
    adds it to kinematics. Bank does not add path gravity.
    """
    w = vehicle.weight_dist_front
    if w < 0.05:
        w = 0.05
    elif w > 0.95:
        w = 0.95
    cop = vehicle.center_of_pressure
    if cop < 0.05:
        cop = 0.05
    elif cop > 0.95:
        cop = 0.95
    L = vehicle.wheelbase if vehicle.wheelbase > 0.5 else 0.5
    h = vehicle.cg_height if vehicle.cg_height > 0.05 else 0.05
    aero_k = 0.5 * rho * vehicle.downforce_coefficient * vehicle.frontal_area

    if isinstance(v, np.ndarray) and v.ndim > 0:
        a_lon = np.asarray(a_lon, dtype=float)
        cos_theta, kappa_v = _broadcast_grade(cos_theta, kappa_v, v)
        sin_phi = _as_like(sin_phi, v)
        curvature = _as_like(curvature, v)
        cos_phi = _cos_phi(sin_phi, v)
        n_static = vehicle.mass * G * cos_theta * cos_phi
        n_vert = vehicle.mass * v * v * (kappa_v + curvature * sin_phi)
        n_aero = aero_k * v * v
        n_f = w * (n_static + n_vert) + cop * n_aero
        n_r = (1.0 - w) * (n_static + n_vert) + (1.0 - cop) * n_aero
        transfer = vehicle.mass * a_lon * h / L
        return np.maximum(n_f - transfer, 0.0), np.maximum(n_r + transfer, 0.0)

    v = float(v)
    a_lon = float(a_lon)
    cos_theta, kappa_v = _broadcast_grade(cos_theta, kappa_v, v)
    sin_phi = _as_like(sin_phi, v)
    curvature = _as_like(curvature, v)
    cos_phi = _cos_phi(sin_phi, v)
    n_static = vehicle.mass * G * cos_theta * cos_phi
    n_vert = vehicle.mass * v * v * (kappa_v + curvature * sin_phi)
    n_aero = aero_k * v * v
    transfer = vehicle.mass * a_lon * h / L
    n_f = w * (n_static + n_vert) + cop * n_aero - transfer
    n_r = (1.0 - w) * (n_static + n_vert) + (1.0 - cop) * n_aero + transfer
    if n_f < 0.0:
        n_f = 0.0
    if n_r < 0.0:
        n_r = 0.0
    return n_f, n_r


def _peak_at_load(mu0, n, n_ref, lam, u_max):
    if isinstance(n, np.ndarray) and n.ndim > 0:
        n = np.maximum(n, 0.0)
        if abs(lam) < 1e-12:
            return u_max * mu0 * n
        mu = mu0 * (n_ref / np.maximum(n, 1.0)) ** lam
        return u_max * mu * n
    n = float(n)
    if n <= 0.0:
        return 0.0
    if abs(lam) < 1e-12:
        return u_max * mu0 * n
    mu = mu0 * (n_ref / n) ** lam if n_ref > 1.0 else mu0
    return u_max * mu * n


def _track_width(vehicle):
    t = float(vehicle.track_width)
    return t if t > 0.8 else 0.8


def _roll_stiffness_front(vehicle):
    chi = getattr(vehicle, "roll_stiffness_front", 0.5)
    return float(np.clip(chi, 0.0, 1.0))


def _cg_height(vehicle):
    h = float(vehicle.cg_height)
    return h if h > 0.05 else 0.05


def _apply_lat_transfer(n_axle, dN):
    """Split axle load left/right. dN > 0 loads the right. Clip and conserve."""
    half = 0.5 * n_axle
    n_l = half - dN
    n_r = half + dN
    if isinstance(n_l, np.ndarray) and getattr(n_l, "ndim", 0) > 0:
        n_r = np.where(n_l < 0.0, n_l + n_r, n_r)
        n_l = np.maximum(n_l, 0.0)
        n_l = np.where(n_r < 0.0, n_l + n_r, n_l)
        n_r = np.maximum(n_r, 0.0)
        return n_l, n_r
    n_l = float(n_l)
    n_r = float(n_r)
    if n_l < 0.0:
        n_r = n_l + n_r
        n_l = 0.0
    if n_r < 0.0:
        n_l = n_l + n_r
        n_r = 0.0
    return max(n_l, 0.0), max(n_r, 0.0)


def _split_lr(force, d_left, d_right):
    """Split an axle force L/R in proportion to that corner's peak D."""
    dl = np.maximum(np.asarray(d_left, dtype=float), 0.0)
    dr = np.maximum(np.asarray(d_right, dtype=float), 0.0)
    tot = dl + dr
    tot_safe = np.maximum(tot, 1e-12)
    w_l = np.where(tot > 1e-12, dl / tot_safe, 0.5)
    f = np.asarray(force, dtype=float)
    fl = w_l * f
    fr = f - fl
    if np.ndim(f) == 0 and np.ndim(np.asarray(d_left)) == 0:
        return float(fl), float(fr)
    return fl, fr


def corner_loads(vehicle, v, a_lon=0.0, rho=RHO_AIR_SEA_LEVEL,
                 cos_theta=1.0, kappa_v=0.0, sin_phi=0.0, curvature=0.0):
    """
    Four-corner normal loads (N): FL, FR, RL, RR.

    Starts from axle_loads (static + aero + long transfer), then quasi-static
    lateral transfer. ay = v² κ − g sin φ; ay > 0 (ISO left) loads the right.
    χ = roll_stiffness_front. Inner N is clipped at 0; remainder goes outer.
    """
    n_f, n_r = axle_loads(
        vehicle, v, a_lon=a_lon, rho=rho, cos_theta=cos_theta, kappa_v=kappa_v,
        sin_phi=sin_phi, curvature=curvature,
    )
    like = n_f
    v_b = _as_like(v, like)
    k_b = _as_like(curvature, like)
    s_b = _as_like(sin_phi, like)
    ay = (np.asarray(v_b, dtype=float) ** 2 * np.asarray(k_b, dtype=float)
          - G * np.asarray(s_b, dtype=float))
    if np.ndim(ay) == 0:
        ay = float(ay)
    h = _cg_height(vehicle)
    t = _track_width(vehicle)
    chi = _roll_stiffness_front(vehicle)
    dN = vehicle.mass * ay * h / t
    n_fl, n_fr = _apply_lat_transfer(n_f, chi * dN)
    n_rl, n_rr = _apply_lat_transfer(n_r, (1.0 - chi) * dN)
    return n_fl, n_fr, n_rl, n_rr


def _tire_peak_scale(tire):
    fn = getattr(tire, "peak_scale", None)
    if callable(fn):
        return float(fn())
    return 1.0


def corner_peaks(vehicle, tire, v, a_lon=0.0, rho=RHO_AIR_SEA_LEVEL, u_max=1.0,
                 cos_theta=1.0, kappa_v=0.0, sin_phi=0.0, curvature=0.0):
    """Per-corner Dx, Dy (N) and normal loads. N_ref is static axle / 2."""
    n_fl, n_fr, n_rl, n_rr = corner_loads(
        vehicle, v, a_lon=a_lon, rho=rho, cos_theta=cos_theta, kappa_v=kappa_v,
        sin_phi=sin_phi, curvature=curvature,
    )
    nref_f, nref_r = static_axle_refs(vehicle)
    nref_cf, nref_cr = 0.5 * nref_f, 0.5 * nref_r
    u_max = np.asarray(u_max, dtype=float)
    if u_max.ndim == 0:
        u_max = float(u_max)
    lam = tire.load_sensitivity
    mu_y = tire.effective_mu()
    mu_x = tire.effective_mu_x()
    scale = _tire_peak_scale(tire)

    def _dx_dy(n, nref):
        dx = _peak_at_load(mu_x, n, nref, lam, u_max) * scale
        dy = _peak_at_load(mu_y, n, nref, lam, u_max) * scale
        return dx, dy

    dx_fl, dy_fl = _dx_dy(n_fl, nref_cf)
    dx_fr, dy_fr = _dx_dy(n_fr, nref_cf)
    dx_rl, dy_rl = _dx_dy(n_rl, nref_cr)
    dx_rr, dy_rr = _dx_dy(n_rr, nref_cr)
    return (dx_fl, dy_fl, dx_fr, dy_fr, dx_rl, dy_rl, dx_rr, dy_rr,
            n_fl, n_fr, n_rl, n_rr)


def axle_peaks(vehicle, tire, v, a_lon=0.0, rho=RHO_AIR_SEA_LEVEL, u_max=1.0,
               cos_theta=1.0, kappa_v=0.0, sin_phi=0.0, curvature=0.0):
    """Per-axle Pacejka peaks Dx, Dy (N) and normal loads (sum of corners)."""
    (dx_fl, dy_fl, dx_fr, dy_fr, dx_rl, dy_rl, dx_rr, dy_rr,
     n_fl, n_fr, n_rl, n_rr) = corner_peaks(
        vehicle, tire, v, a_lon=a_lon, rho=rho, u_max=u_max,
        cos_theta=cos_theta, kappa_v=kappa_v, sin_phi=sin_phi,
        curvature=curvature,
    )
    return (dx_fl + dx_fr, dy_fl + dy_fr, dx_rl + dx_rr, dy_rl + dy_rr,
            n_fl + n_fr, n_rl + n_rr)


def axle_grip(vehicle, tire, v, a_lon=0.0, rho=RHO_AIR_SEA_LEVEL, u_max=1.0,
              cos_theta=1.0, kappa_v=0.0, sin_phi=0.0, curvature=0.0):
    """Per-axle peak lateral force D_y (N) at the current load."""
    _dx_f, dy_f, _dx_r, dy_r, n_f, n_r = axle_peaks(
        vehicle, tire, v, a_lon=a_lon, rho=rho, u_max=u_max,
        cos_theta=cos_theta, kappa_v=kappa_v, sin_phi=sin_phi, curvature=curvature,
    )
    return dy_f, dy_r, n_f, n_r


def grip_force(vehicle, tire, v, rho=RHO_AIR_SEA_LEVEL, u_max=1.0, a_lon=0.0,
               cos_theta=1.0, kappa_v=0.0, sin_phi=0.0, curvature=0.0):
    """Sum of axle D_y (N). Bicycle cornering is limited by the first axle."""
    f_f, f_r, _nf, _nr = axle_grip(
        vehicle, tire, v, a_lon=a_lon, rho=rho, u_max=u_max,
        cos_theta=cos_theta, kappa_v=kappa_v, sin_phi=sin_phi, curvature=curvature,
    )
    return f_f + f_r


def _driven_fx_cap(vehicle, fx_f, fx_r, f_eng):
    kind = str(vehicle.drivetrain).upper()
    fx_f = np.asarray(fx_f, dtype=float)
    fx_r = np.asarray(fx_r, dtype=float)
    f_eng = np.asarray(f_eng, dtype=float)
    if kind == "FWD":
        out = np.minimum(f_eng, fx_f)
    elif kind == "AWD":
        split = float(np.clip(vehicle.awd_torque_front, 0.0, 1.0))
        out = np.minimum(f_eng * split, fx_f) + np.minimum(f_eng * (1.0 - split), fx_r)
    else:
        out = np.minimum(f_eng, fx_r)
    if np.ndim(out) == 0:
        return float(out)
    return out


def _leftover_axles(vehicle, tire, v, a_lon, curvature, rho, u_max,
                    cos_theta=1.0, kappa_v=0.0, sin_phi=0.0):
    (dx_fl, dy_fl, dx_fr, dy_fr, dx_rl, dy_rl, dx_rr, dy_rr,
     _nfl, _nfr, _nrl, _nrr) = corner_peaks(
        vehicle, tire, v, a_lon=a_lon, rho=rho, u_max=u_max,
        cos_theta=cos_theta, kappa_v=kappa_v, sin_phi=sin_phi,
        curvature=curvature,
    )
    f_lat = np.abs(vehicle.mass * v * v * curvature - vehicle.mass * G * sin_phi)
    fy_f, fy_r = lateral_axle_forces(vehicle, f_lat)
    fy_fl, fy_fr = _split_lr(fy_f, dy_fl, dy_fr)
    fy_rl, fy_rr = _split_lr(fy_r, dy_rl, dy_rr)
    left_f = (combined_slip_fx(dx_fl, fy_fl, dy_fl)
              + combined_slip_fx(dx_fr, fy_fr, dy_fr))
    left_r = (combined_slip_fx(dx_rl, fy_rl, dy_rl)
              + combined_slip_fx(dx_rr, fy_rr, dy_rr))
    return left_f, left_r


def _corner_speed_constant_mu(k, vehicle, tire, rho, u_max, cos_theta=1.0,
                             kappa_v=0.0):
    """Closed form when load sensitivity is off and there is no aero (linear in v^2)."""
    mu = float(u_max) * tire.effective_mu() * _tire_peak_scale(tire)
    m = vehicle.mass
    aero_term = mu * 0.5 * rho * vehicle.downforce_coefficient * vehicle.frontal_area
    vert_term = mu * m * float(kappa_v)
    denom = m * k - aero_term - vert_term
    if denom <= 1e-9:
        return vehicle.top_speed
    v_sq = (mu * m * G * float(cos_theta)) / denom
    if v_sq <= 0:
        return vehicle.top_speed
    return float(min(np.sqrt(v_sq), vehicle.top_speed))


def _corner_residual(vs, k_signed, vehicle, tire, rho, u_max, cos_theta,
                     kappa_v, sin_theta, sin_phi):
    """Positive ⇒ too fast to hold the turn. vs is v². Scalar or array."""
    vs = np.maximum(np.asarray(vs, dtype=float), 0.0)
    v = np.sqrt(vs)
    sin_theta = np.asarray(sin_theta, dtype=float)
    sin_phi = np.asarray(sin_phi, dtype=float)
    k_signed = np.asarray(k_signed, dtype=float)
    u_max = np.asarray(u_max, dtype=float)
    flat = np.abs(sin_theta) < 1e-9
    a_lon = np.where(flat, 0.0, G * sin_theta)
    (dx_fl, dy_fl, dx_fr, dy_fr, dx_rl, dy_rl, dx_rr, dy_rr,
     _nfl, _nfr, _nrl, _nrr) = corner_peaks(
        vehicle, tire, v, a_lon=a_lon, rho=rho, u_max=u_max,
        cos_theta=cos_theta, kappa_v=kappa_v, sin_phi=sin_phi,
        curvature=k_signed,
    )
    m = vehicle.mass
    f_lat = np.abs(m * vs * k_signed - m * G * sin_phi)
    fy_f, fy_r = lateral_axle_forces(vehicle, f_lat)
    pure = np.maximum(fy_f - (dy_fl + dy_fr), fy_r - (dy_rl + dy_rr))
    f_drag = drag_force(vehicle, v, rho=rho)
    fx_need = f_drag + m * G * sin_theta
    f_eng = max_engine_drive_force(vehicle, np.maximum(v, 0.1))
    over_drive = (fx_need >= 0.0) & (fx_need > f_eng + 1e-6)
    over_brake = (fx_need < 0.0) & (-fx_need > float(vehicle.max_brake_force) + 1e-6)
    fx_f, fx_r = split_longitudinal_force(vehicle, fx_need)
    fx_fl, fx_fr = _split_lr(fx_f, dx_fl, dx_fr)
    fx_rl, fx_rr = _split_lr(fx_r, dx_rl, dx_rr)
    fy_fl, fy_fr = _split_lr(fy_f, dy_fl, dy_fr)
    fy_rl, fy_rr = _split_lr(fy_r, dy_rl, dy_rr)
    dy_f_left = (combined_slip_fy(dy_fl, fx_fl, dx_fl)
                 + combined_slip_fy(dy_fr, fx_fr, dx_fr))
    dy_r_left = (combined_slip_fy(dy_rl, fx_rl, dx_rl)
                 + combined_slip_fy(dy_rr, fx_rr, dx_rr))
    grade = np.maximum(fy_f - dy_f_left, fy_r - dy_r_left)
    grade = np.where(over_drive | over_brake, 1.0, grade)
    out = np.where(flat, pure, grade)
    if np.ndim(out) == 0:
        return float(out)
    return out


def corner_speed_limit(curvature, vehicle, tire, rho=RHO_AIR_SEA_LEVEL,
                       u_max=1.0, cos_theta=1.0, kappa_v=0.0, sin_theta=0.0,
                       sin_phi=0.0):
    """
    Maximum speed (m/s) at which the car can hold a corner of given curvature
    (1/m) at utilization u_max.

    Flat: pure lateral, a_x = 0. Bicycle: the slower of the two axles to D_y
    (each D_y is the sum of inner+outer). With no aero, constant mu, φ = 0,
    and identity peak_scale both axles saturate at v = sqrt(mu g r).

    Grade (a_path = 0): F_x = drag + m g sin(θ) eats the ellipse, and load
    transfer uses a_lon = g sin(θ). N still includes mg cos(θ)cos(φ) + m v² κ_v
    + m v² κ sin(φ). Lateral demand is |m v² κ − m g sin φ|.

    `curvature` (and the elevation/bank/u_max args) may be arrays; QSS uses
    that path so Spa's 3500 samples are one bisection, not 3500 Python loops.
    """
    k_signed = np.asarray(curvature, dtype=float)
    scalar = k_signed.ndim == 0
    if scalar:
        k_signed_s = float(k_signed)
        k = abs(k_signed_s)
        if k < 1e-9:
            return vehicle.top_speed
        u_max_s = float(np.asarray(u_max).reshape(-1)[0])
        cos_theta_s = float(np.asarray(cos_theta).reshape(-1)[0])
        kappa_v_s = float(np.asarray(kappa_v).reshape(-1)[0])
        sin_theta_s = float(np.asarray(sin_theta).reshape(-1)[0])
        sin_phi_s = float(np.asarray(sin_phi).reshape(-1)[0])
        no_aero = abs(float(vehicle.downforce_coefficient)) < 1e-12
        flat = abs(sin_theta_s) < 1e-9
        unbanked = abs(sin_phi_s) < 1e-9
        if flat and unbanked and no_aero and abs(tire.load_sensitivity) < 1e-12:
            return _corner_speed_constant_mu(
                k, vehicle, tire, rho, u_max_s,
                cos_theta=cos_theta_s, kappa_v=kappa_v_s,
            )
        vs_hi = vehicle.top_speed ** 2
        r0 = _corner_residual(
            0.0, k_signed_s, vehicle, tire, rho, u_max_s, cos_theta_s,
            kappa_v_s, sin_theta_s, sin_phi_s,
        )
        r1 = _corner_residual(
            vs_hi, k_signed_s, vehicle, tire, rho, u_max_s, cos_theta_s,
            kappa_v_s, sin_theta_s, sin_phi_s,
        )
        if r0 >= 0:
            return 0.0
        if r1 < 0:
            return vehicle.top_speed
        lo, hi = 0.0, vs_hi
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if _corner_residual(
                mid, k_signed_s, vehicle, tire, rho, u_max_s, cos_theta_s,
                kappa_v_s, sin_theta_s, sin_phi_s,
            ) > 0.0:
                hi = mid
            else:
                lo = mid
        return float(np.sqrt(0.5 * (lo + hi)))

    n = k_signed.size
    u_max = np.broadcast_to(np.asarray(u_max, dtype=float), (n,)).copy()
    cos_theta = np.broadcast_to(np.asarray(cos_theta, dtype=float), (n,)).copy()
    kappa_v = np.broadcast_to(np.asarray(kappa_v, dtype=float), (n,)).copy()
    sin_theta = np.broadcast_to(np.asarray(sin_theta, dtype=float), (n,)).copy()
    sin_phi = np.broadcast_to(np.asarray(sin_phi, dtype=float), (n,)).copy()
    out = np.full(n, float(vehicle.top_speed))
    k = np.abs(k_signed)
    active = k >= 1e-9
    if not np.any(active):
        return out
    vs_hi = float(vehicle.top_speed) ** 2
    ka, ua, cta, kva, sta, spa = (
        k_signed[active], u_max[active], cos_theta[active],
        kappa_v[active], sin_theta[active], sin_phi[active],
    )
    r0 = _corner_residual(
        np.zeros_like(ka), ka, vehicle, tire, rho, ua, cta, kva, sta, spa,
    )
    r1 = _corner_residual(
        np.full_like(ka, vs_hi), ka, vehicle, tire, rho, ua, cta, kva, sta, spa,
    )
    zero = r0 >= 0.0
    top = (~zero) & (r1 < 0.0)
    bisect = ~(zero | top)
    vs_lo = np.zeros(int(np.count_nonzero(bisect)))
    vs_hi_a = np.full_like(vs_lo, vs_hi)
    if np.any(bisect):
        kb, ub, ctb, kvb, stb, spb = (
            ka[bisect], ua[bisect], cta[bisect], kva[bisect], sta[bisect], spa[bisect],
        )
        for _ in range(48):
            mid = 0.5 * (vs_lo + vs_hi_a)
            too_fast = _corner_residual(
                mid, kb, vehicle, tire, rho, ub, ctb, kvb, stb, spb,
            ) > 0.0
            vs_hi_a = np.where(too_fast, mid, vs_hi_a)
            vs_lo = np.where(too_fast, vs_lo, mid)
    sub = np.empty(ka.shape, dtype=float)
    sub[zero] = 0.0
    sub[top] = float(vehicle.top_speed)
    sub[bisect] = np.sqrt(0.5 * (vs_lo + vs_hi_a))
    out[active] = sub
    return out


def max_traction_accel(vehicle, tire, v, rho=RHO_AIR_SEA_LEVEL,
                       curvature=0.0, u_max=1.0, cos_theta=1.0, kappa_v=0.0,
                       sin_phi=0.0):
    """Tire+aero forward accel (m/s^2). QSS adds -g sin(θ) along the path."""
    f_eng = max_engine_drive_force(vehicle, v)
    f_drag = drag_force(vehicle, v, rho=rho)
    a = 0.0
    for _ in range(3):
        fx_f, fx_r = _leftover_axles(
            vehicle, tire, v, a, curvature, rho, u_max,
            cos_theta=cos_theta, kappa_v=kappa_v, sin_phi=sin_phi,
        )
        f_drive = _driven_fx_cap(vehicle, fx_f, fx_r, f_eng)
        a_new = max(f_drive - f_drag, 0.0) / vehicle.mass
        if abs(a_new - a) < 1e-4:
            return a_new
        a = 0.5 * a + 0.5 * a_new
    return a


def max_braking_decel(vehicle, tire, v, rho=RHO_AIR_SEA_LEVEL,
                      curvature=0.0, u_max=1.0, cos_theta=1.0, kappa_v=0.0,
                      sin_phi=0.0):
    """Tire+aero braking magnitude (m/s^2). QSS adds -g sin(θ) along the path."""
    f_drag = drag_force(vehicle, v, rho=rho)
    bias = float(np.clip(vehicle.brake_bias_front, 0.05, 0.95))
    f_hyd_f = bias * vehicle.max_brake_force
    f_hyd_r = (1.0 - bias) * vehicle.max_brake_force
    a = 0.0
    for _ in range(3):
        fx_f, fx_r = _leftover_axles(
            vehicle, tire, v, -a, curvature, rho, u_max,
            cos_theta=cos_theta, kappa_v=kappa_v, sin_phi=sin_phi,
        )
        f_brake = min(f_hyd_f, fx_f) + min(f_hyd_r, fx_r)
        a_new = (f_brake + f_drag) / vehicle.mass
        if abs(a_new - a) < 1e-4:
            return a_new
        a = 0.5 * a + 0.5 * a_new
    return a
