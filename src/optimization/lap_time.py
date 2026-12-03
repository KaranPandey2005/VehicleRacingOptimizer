"""
Lap time integration and summary telemetry derived from a solved speed profile.

Lap time:
    t = integral of ds / v(s) around the closed loop, approximated with the
    trapezoidal rule on 1/v (more accurate than using ds/v_avg with the
    arithmetic mean of endpoint speeds, since time-per-distance is convex in v).

Longitudinal acceleration (for telemetry / G-analysis):
    a_lon[i] approximated from finite differences of v^2 over ds:
        a_lon = (v[i+1]^2 - v[i]^2) / (2*ds)

Lateral acceleration:
    a_lat = v^2 * curvature
"""

import numpy as np


def segment_dt(profile):
    """Time (s) on each polyline segment, including the wrap to s=0."""
    v = np.asarray(profile["v"], dtype=float)
    ds = np.asarray(profile["ds"], dtype=float)
    if profile.get("standing_start"):
        # Do not wrap 1/v onto v[0]=0 (that is ~10 s for the first 2 m
        # and another ~10 s at the line). Constant-a on each segment;
        # last meters into the line at v[-1].
        v_end = np.concatenate([v[1:], v[-1:]])
        denom = np.maximum(v + v_end, 0.2)
        return 2.0 * ds / denom
    inv_v = 1.0 / np.maximum(v, 0.1)
    return 0.5 * (inv_v + np.roll(inv_v, -1)) * ds


def compute_lap_time(profile):
    """Integrate ds/v around the closed loop using the trapezoidal rule on 1/v."""
    return float(np.sum(segment_dt(profile)))


def compute_telemetry(profile):
    """Derive acceleration channels and summary stats from a solved speed profile."""
    v = np.asarray(profile["v"], dtype=float)
    ds = np.asarray(profile["ds"], dtype=float)
    curvature = profile["curvature"]

    if profile.get("standing_start"):
        # Open lap: do not treat v[-1] → v[0]=0 as a 30 g stop at the line.
        v_next = np.concatenate([v[1:], v[-1:]])
    else:
        v_next = np.roll(v, -1)
    a_lon = (v_next ** 2 - v ** 2) / (2.0 * np.maximum(ds, 1e-6))
    a_lat = v ** 2 * curvature

    return {
        "a_lon": a_lon,
        "a_lat": a_lat,
        "max_speed": float(np.max(v)),
        "min_speed": float(np.min(v)),
        "max_speed_kmh": float(np.max(v) * 3.6),
        "peak_lon_accel_g": float(np.max(a_lon) / 9.81),
        "peak_lon_decel_g": float(-np.min(a_lon) / 9.81),
        "peak_lat_accel_g": float(np.max(np.abs(a_lat)) / 9.81),
    }
