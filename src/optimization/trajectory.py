"""
Phase 5: CasADi racing-line optimizer.

The path is a classic racing-line *shape* through each detected corner
(outside on entry, inside at the apex, outside on exit), with C1 half-cosine
blends. Transition length follows the curvature *span* of that corner plus a
short straight lead — not a fraction of the gap to the next apex. A long
blend sits parallel to the road on the inside and *tightens* the corner.

Half-cosine is only C1, and QSS uses Frenet n_ss, so knot kinks spike |κ|
above the road. A ~12 m wrap-Gaussian on small tracks drops rectangle kmax
below the road; 2 m left the spikes in and the search threw the line away.

Every curvature peak is a decision corner. Greedy starts from a wide
out-in-out (not n=0). If that line already beats the middle, skip the
thermal grid and IPOPT finite-diff (Spa minutes → one extra QSS).
CasADi still polishes small tracks when the search is close. The
centerline is only kept if it still wins.

Each QSS cost eval is thermally consistent (QSS at T0 → 3-zone T(s) →
QSS with μ(T_surface)). That makes Spa optimized slower than a cold-start
μ cost. The NLP is still one flying lap; a stint is Simulator(n_laps).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from src.optimization.racing_line import (
    geometric_racing_line, line_from_offset,
    _half_cosine_periodic, apex_bias_m,
)
from src.optimization.lap_time import compute_lap_time
from src.optimization.safety import safety_metrics, objective_cost
from src.vehicle.aero import RHO_AIR_SEA_LEVEL
from src.vehicle.thermal import ThermalModel, qss_with_thermal
from src.weather.weather import Weather


def casadi_available() -> bool:
    try:
        import casadi  # noqa: F401
        return True
    except ImportError:
        return False


def _walk_span(k_abs, start, step, thresh):
    """Samples from `start` toward `step` (±1) while |κ| stays above thresh."""
    n = len(k_abs)
    i = int(start)
    steps = 0
    limit = max(n // 4, 2)
    while steps < limit:
        j = (i + step) % n
        if float(k_abs[j]) < thresh:
            break
        i = j
        steps += 1
    return steps


def _detect_corners(track, max_corners=None):
    """Return apex stations, turn sign (+ left), and transition length (m)."""
    s = track.s
    k = track.curvature
    length = float(track.length)
    ds = float(np.median(np.diff(s))) if len(s) > 1 else 1.0
    k_abs = np.abs(k)
    height = max(0.006, 0.15 * np.percentile(k_abs, 80))
    min_sep = max(int(35.0 / max(ds, 0.5)), 5)
    n = len(k_abs)
    pad = min_sep + 2
    k_ext = np.concatenate([k_abs[-pad:], k_abs, k_abs[:pad]])
    peaks_ext, props = find_peaks(k_ext, height=height, distance=min_sep)
    peaks = peaks_ext - pad
    keep = (peaks >= 0) & (peaks < n)
    peaks = peaks[keep]
    heights = props["peak_heights"][keep]
    # Deduplicate wrap-around detections of the same apex.
    if peaks.size:
        order = np.argsort(peaks)
        peaks, heights = peaks[order], heights[order]
        uniq_p, uniq_h = [int(peaks[0])], [float(heights[0])]
        for p, h in zip(peaks[1:], heights[1:]):
            if p - uniq_p[-1] < min_sep:
                if h > uniq_h[-1]:
                    uniq_p[-1], uniq_h[-1] = int(p), float(h)
            else:
                uniq_p.append(int(p))
                uniq_h.append(float(h))
        if len(uniq_p) > 1 and (uniq_p[0] + n - uniq_p[-1]) < min_sep:
            if uniq_h[0] >= uniq_h[-1]:
                uniq_p.pop()
                uniq_h.pop()
            else:
                uniq_p.pop(0)
                uniq_h.pop(0)
        peaks = np.array(uniq_p)
        heights = np.array(uniq_h)
    else:
        return []

    if max_corners is not None and peaks.size > max_corners:
        strongest = np.argsort(heights)[::-1][:max_corners]
        peaks_sel = peaks[strongest]
        heights_sel = heights[strongest]
        order_s = np.argsort(peaks_sel)
        peaks = peaks_sel[order_s]
        heights = heights_sel[order_s]

    peak_s = s[peaks].astype(float)
    signs = np.sign(k[peaks])
    signs[signs == 0.0] = 1.0

    if peak_s.size == 1:
        gaps = np.array([length])
    else:
        gaps = np.diff(np.concatenate([peak_s, peak_s[:1] + length]))
    # Cap so neighbouring out-in-out knots cannot interleave (Spa).
    gap_cap = np.minimum(np.clip(0.42 * gaps, 10.0, 90.0), 0.45 * gaps)

    corners = []
    n_c = len(peaks)
    for i, idx in enumerate(peaks):
        h = float(heights[i])
        thresh = max(0.45 * h, 0.5 * height)
        span_in = _walk_span(k_abs, idx, -1, thresh) * ds
        span_out = _walk_span(k_abs, idx, 1, thresh) * ds
        # Half the arc plus a short straight lead: enough n_ss at the apex
        # to *widen* the path. 0.38 of a 400 m gap was ~150 m and sat
        # concentric-inside (tighter than the road).
        lead = float(np.clip(0.30 * (span_in + span_out), 8.0, 40.0))
        tr_in = min(span_in + lead, float(gap_cap[(i - 1) % n_c]))
        tr_out = min(span_out + lead, float(gap_cap[i]))
        tr_in = max(tr_in, 8.0)
        tr_out = max(tr_out, 8.0)
        corners.append({
            "s": float(s[idx]),
            "sign": float(signs[i]),
            "trans": 0.5 * (tr_in + tr_out),
            "trans_in": tr_in,
            "trans_out": tr_out,
        })
    return corners


def _offset_from_z(track, z, corners, apex_shift=0.0):
    """z = [n_out_0, n_in_0, n_out_1, n_in_1, ...] magnitudes in meters."""
    z = np.asarray(z, dtype=float).flatten()
    knots_s = []
    knots_n = []
    for i, c in enumerate(corners):
        n_out = float(z[2 * i])
        n_in = float(z[2 * i + 1])
        sgn = c["sign"]
        sa = c["s"] + float(apex_shift)
        tr_in = float(c.get("trans_in", c["trans"]))
        tr_out = float(c.get("trans_out", c["trans"]))
        knots_s.extend([sa - tr_in, sa, sa + tr_out])
        knots_n.extend([-sgn * n_out, sgn * n_in, -sgn * n_out])
    offset = _half_cosine_periodic(track.s, knots_s, knots_n, track.length)
    ds = float(np.median(np.diff(track.s))) if len(track.s) > 1 else 1.0
    # Half-cosine is only C1; Frenet κ uses n_ss so knot kinks spike |κ|
    # above the road. ~12 m wrap-Gaussian on small tracks (rectangle).
    # Spa: 4 m left the spikes in and greedy threw the line away. ~0.5 of
    # median transition (~22 m) drops kmax under the road and a full-width
    # out-in-out beats the OSM centerline. Do not go back to 150 m blends.
    if len(corners) <= 8:
        sigma_m = 12.0
    else:
        med = float(np.median([float(c["trans"]) for c in corners]))
        sigma_m = float(np.clip(0.50 * med, 16.0, 24.0))
    sigma = max(sigma_m / max(ds, 0.5), 1.0)
    return gaussian_filter1d(offset, sigma=sigma, mode="wrap")


def _line_from_z(track, z, corners, edge_margin, apex_shift=0.0):
    n = _offset_from_z(track, z, corners, apex_shift=apex_shift)
    return line_from_offset(track, n, edge_margin=edge_margin)


def _score_profile(track, vehicle, tire, profile, driving_mode, rho):
    t = compute_lap_time(profile)
    if driving_mode is None or (
        driving_mode.w_risk == 0.0 and driving_mode.w_tire == 0.0
    ):
        return t, t
    metrics = safety_metrics(profile, track, vehicle, tire, rho=rho)
    return objective_cost(t, metrics, driving_mode), t


def _qss_lap(track, vehicle, tire, safety_factor, z, corners, edge_margin,
             apex_shift=0.0, rho=RHO_AIR_SEA_LEVEL, driving_mode=None,
             thermal=None, t_amb_c=None, t0_c=None, grip_s=None):
    line = _line_from_z(track, z, corners, edge_margin, apex_shift=apex_shift)
    thermal, t_amb_c, t0_c = _thermal_args(vehicle, thermal, t_amb_c, t0_c)
    profile, _th = qss_with_thermal(
        track, vehicle, tire, thermal, line, safety_factor, rho,
        t_amb_c, t0_c, grip_s=grip_s,
    )
    cost, t = _score_profile(track, vehicle, tire, profile, driving_mode, rho)
    return cost, t, line


def _thermal_args(vehicle, thermal, t_amb_c, t0_c):
    if thermal is None:
        thermal = ThermalModel.from_vehicle(vehicle)
    if t_amb_c is None:
        t_amb_c = Weather().ambient_temp_c
    if t0_c is None:
        t0_c = Weather().track_temp_c
    return thermal, float(t_amb_c), float(t0_c)


def _keep_callback(owner, name, cb):
    # CasADi Callbacks are destroyed if Python drops the last reference
    # before IPOPT finishes (and we reuse them after solve for eval).
    setattr(owner, name, cb)


def _solve_qss(track, vehicle, tire, safety_factor, n_max, edge_margin,
               corners, apex_shift, z0, verbose=False, rho=RHO_AIR_SEA_LEVEL,
               driving_mode=None, thermal=None, t_amb_c=None, t0_c=None,
               grip_s=None):
    import casadi as ca

    n_z = 2 * len(corners)
    z0 = np.clip(np.asarray(z0, dtype=float).flatten(), 0.0, n_max)

    class QssLap(ca.Callback):
        def __init__(self):
            ca.Callback.__init__(self)
            self.construct(
                "qss_lap",
                {"enable_fd": True, "enable_forward": False, "enable_reverse": False,
                 "fd_method": "forward",
                 "fd_options": {"h": 5e-2}},
            )

        def get_n_in(self):
            return 1

        def get_n_out(self):
            return 1

        def get_sparsity_in(self, _i):
            return ca.Sparsity.dense(n_z, 1)

        def get_sparsity_out(self, _i):
            return ca.Sparsity.dense(1, 1)

        def eval(self, args):
            z = np.array(args[0]).flatten()
            cost, _t, _line = _qss_lap(
                track, vehicle, tire, safety_factor, z, corners, edge_margin,
                apex_shift, rho=rho, driving_mode=driving_mode,
                thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
            )
            return [float(cost)]

    cb = QssLap()
    _keep_callback(_solve_qss, "_cb", cb)

    opti = ca.Opti()
    z = opti.variable(n_z)
    opti.minimize(cb(z))
    opti.subject_to(opti.bounded(0.0, z, n_max))
    opti.set_initial(z, z0)

    opts = {
        "ipopt.print_level": 3 if verbose else 0,
        "print_time": verbose,
        "ipopt.max_iter": 25 if n_z <= 12 else 8,
        "ipopt.tol": 1e-4,
        "ipopt.acceptable_tol": 1e-3,
        "ipopt.acceptable_iter": 4,
        "ipopt.hessian_approximation": "limited-memory",
        "ipopt.limited_memory_max_history": 8,
        "ipopt.sb": "yes",
    }
    opti.solver("ipopt", opts)
    try:
        sol = opti.solve()
        z_val = np.array(sol.value(z)).flatten()
    except Exception:
        z_val = np.array(opti.debug.value(z)).flatten()
        if verbose:
            print("IPOPT (QSS) did not declare success:",
                  opti.stats().get("return_status"),
                  "using last iterate")
    return np.clip(z_val, 0.0, n_max)


def _greedy_corners_qss(track, vehicle, tire, safety_factor, n_max, edge_margin,
                        corners, apex_shift, verbose=False, rho=RHO_AIR_SEA_LEVEL,
                        driving_mode=None, thermal=None, t_amb_c=None, t0_c=None,
                        grip_s=None):
    """
    Visit every detected corner (strongest |κ| first). Try a small grid of
    outside/inside amplitudes and keep a change only if the objective improves.

    Attack (w_risk = w_tire = 0) is pure lap time. Race/Safe can refuse a
    wider line if wall risk / tire stress outweigh the seconds saved.
    """
    n_z = 2 * len(corners)
    # Start from a wide out-in-out, not the centerline. n=0 first made the
    # search keep the middle whenever knot κ spikes made a cut slower.
    z = np.full(n_z, n_max)
    best_cost, _t, _ = _qss_lap(
        track, vehicle, tire, safety_factor, z, corners, edge_margin, apex_shift,
        rho=rho, driving_mode=driving_mode,
        thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
    )
    cost0, _t0, _ = _qss_lap(
        track, vehicle, tire, safety_factor, np.zeros(n_z), corners, edge_margin,
        apex_shift, rho=rho, driving_mode=driving_mode,
        thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
    )
    if cost0 < best_cost - 1e-4:
        z[:] = 0.0
        best_cost = cost0
    strength = []
    for c in corners:
        idx = int(np.argmin(np.abs(track.s - c["s"])))
        strength.append(abs(float(track.curvature[idx])))
    order = np.argsort(strength)[::-1]
    # Spa has ~27 corners; 4×4 trials × thermal QSS is hours. Keep the
    # fine grid on small tracks; on a real circuit try only 0 / full width.
    if len(corners) > 12:
        grid = n_max * np.array([0.0, 1.00])
    else:
        grid = n_max * np.array([0.0, 0.40, 0.75, 1.00])
    if verbose:
        print(f"Phase 5: greedy QSS over {len(corners)} corners "
              f"({len(grid) ** 2} trials each).", flush=True)
    for i in order:
        pair = (float(z[2 * i]), float(z[2 * i + 1]))
        local = best_cost
        for a in grid:
            for b in grid:
                z[2 * i] = a
                z[2 * i + 1] = b
                cost, _t, _ = _qss_lap(
                    track, vehicle, tire, safety_factor, z, corners,
                    edge_margin, apex_shift, rho=rho, driving_mode=driving_mode,
                    thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
                )
                if cost < local - 1e-4:
                    local = cost
                    pair = (float(a), float(b))
        z[2 * i], z[2 * i + 1] = pair
        if verbose and local < best_cost - 1e-4:
            print(f"  s={corners[i]['s']:.0f} m  n_out={pair[0]:.2f}  "
                  f"n_in={pair[1]:.2f}  J {best_cost:.2f} -> {local:.2f}",
                  flush=True)
        best_cost = local
    return z


def optimized_racing_line(track, vehicle, tire, safety_factor=1.0,
                          edge_margin=0.5, verbose=False, rho=RHO_AIR_SEA_LEVEL,
                          driving_mode=None, thermal=None, t_amb_c=None,
                          t0_c=None, grip_s=None):
    """
    Racing line under bicycle QSS + 3-zone μ(T_surface). Attack minimizes lap time;
    Race/Safe minimize J = w_t*t + w_r*risk + w_s*tire_stress.

    grip_s: optional wet μ(s,n) callable/array, resampled for every guess.
    """
    thermal, t_amb_c, t0_c = _thermal_args(vehicle, thermal, t_amb_c, t0_c)
    n_max = max(track.width / 2.0 - edge_margin, 0.05 * track.width / 2.0)
    center = geometric_racing_line(track)
    center["solver_ok"] = False
    center["used_fallback"] = True
    prof_c, _th = qss_with_thermal(
        track, vehicle, tire, thermal, center, safety_factor, rho,
        t_amb_c, t0_c, grip_s=grip_s,
    )
    t_cen = compute_lap_time(prof_c)
    center["centerline_lap_time"] = t_cen
    center["fine_lap_time"] = t_cen

    corners = _detect_corners(track)
    if not corners:
        if verbose:
            print("Phase 5: no corners detected; using centerline.")
        return center
    center["n_corners"] = len(corners)

    apex_shift = apex_bias_m(vehicle)
    # F3 late-apex bias clips to 20 m, which is longer than Spa's tightest
    # transition and dumps the cut off the peak (wide line slower than
    # centerline → hours of greedy). Keep the shift inside the corner.
    min_tr = min(float(c["trans"]) for c in corners)
    apex_shift = float(np.clip(apex_shift, -0.25 * min_tr, 0.25 * min_tr))
    n_z = 2 * len(corners)
    if verbose:
        z_note = ""
        z_arr = getattr(track, "z", None)
        if z_arr is not None and float(np.ptp(np.asarray(z_arr, dtype=float))) > 0.25:
            z_note = ", with elevation"
        print(f"Phase 5: optimizing {len(corners)} corners "
              f"({n_z} decision variables), thermally consistent QSS{z_note}.",
              flush=True)

    try:
        z = np.full(n_z, n_max)
        cost_g, t_g, _ = _qss_lap(
            track, vehicle, tire, safety_factor, z, corners, edge_margin,
            apex_shift, rho=rho, driving_mode=driving_mode,
            thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
        )
        # Rectangle and Spa: a full-width out-in-out with enough n_ss
        # smoothing can already beat the middle. Spa greedy is 27×2×2
        # thermal QSS (tens of minutes). Skip it when the wide line wins.
        already_fast = t_g < t_cen - 0.20
        if already_fast:
            if verbose:
                print(
                    f"Phase 5: wide out-in-out {t_g:.2f} s vs centerline "
                    f"{t_cen:.2f} s; skipping greedy/IPOPT.",
                    flush=True,
                )
        else:
            z = _greedy_corners_qss(
                track, vehicle, tire, safety_factor, n_max, edge_margin,
                corners, apex_shift, verbose=verbose, rho=rho,
                driving_mode=driving_mode,
                thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
            )
            cost_g, t_g, _ = _qss_lap(
                track, vehicle, tire, safety_factor, z, corners, edge_margin,
                apex_shift, rho=rho, driving_mode=driving_mode,
                thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
            )
            # IPOPT finite-diff on 54 Spa variables is another ~200 thermal
            # QSS evals. Polish small tracks only when greedy is still close.
            if casadi_available() and n_z <= 12 and t_g > t_cen - 0.15:
                z_p = _solve_qss(
                    track, vehicle, tire, safety_factor, n_max, edge_margin,
                    corners, apex_shift, z, verbose=verbose, rho=rho,
                    driving_mode=driving_mode,
                    thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
                )
                cost_p, t_p, _ = _qss_lap(
                    track, vehicle, tire, safety_factor, z_p, corners,
                    edge_margin, apex_shift, rho=rho,
                    driving_mode=driving_mode,
                    thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
                )
                if cost_p <= cost_g + 1e-3:
                    z = z_p
                    t_g = t_p
    except Exception as exc:
        if verbose:
            print(f"Phase 5 NLP failed ({exc}); using centerline.")
        return center

    cost_opt, t_opt, line = _qss_lap(
        track, vehicle, tire, safety_factor, z, corners, edge_margin, apex_shift,
        rho=rho, driving_mode=driving_mode,
        thermal=thermal, t_amb_c=t_amb_c, t0_c=t0_c, grip_s=grip_s,
    )
    line["solver_ok"] = True
    line["used_fallback"] = False
    line["fine_lap_time"] = t_opt
    line["centerline_lap_time"] = t_cen
    line["objective_cost"] = cost_opt
    line["n_corners"] = len(corners)
    line["coeffs"] = z

    cost_cen, _ = _score_profile(
        track, vehicle, tire, prof_c, driving_mode, rho,
    )
    if cost_opt > cost_cen + 0.02:
        print(
            f"Phase 5: no better objective than centerline "
            f"(J {cost_opt:.2f} vs {cost_cen:.2f}); keeping centerline."
        )
        center["solver_ok"] = True
        center["used_fallback"] = True
        return center

    return line
