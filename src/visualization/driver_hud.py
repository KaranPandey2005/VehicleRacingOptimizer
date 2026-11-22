"""
Driver HUD sampling: 4-corner loads and Δt vs a ghost lap.

Not in-car, not LiDAR, not TPMS. Δ is sim time at the same centerline
station s (track.s), so two lines on one track still compare.
Negative Δ means the live car reached that station first (ahead of ghost).
"""

from __future__ import annotations

import numpy as np

from src.visualization.lap_replay import node_times

_SAMPLE_KEYS = (
    "n_fl", "n_fr", "n_rl", "n_rr",
    "n_front", "n_rear",
    "t_front", "t_rear",
    "u", "u_front", "u_rear",
    "wear_index",
)


def _profile_s(result):
    return np.asarray(result.profile["s"], dtype=float)


def time_at_s(result, s_query):
    """Sim time (s from SF) when the car is at centerline station s_query."""
    s = _profile_s(result)
    t, _lap = node_times(result.profile)
    if s.size == 0:
        return 0.0
    sq = float(np.clip(s_query, float(s[0]), float(s[-1])))
    return float(np.interp(sq, s, t))


def ghost_delta(live, ghost, s):
    """
    Δ = t_live(s) − t_ghost(s). None if there is no comparable ghost.

    Same object or same track_name required. Different tracks → None.
    """
    if live is None or ghost is None:
        return None
    if str(getattr(live, "track_name", "")) != str(getattr(ghost, "track_name", "")):
        return None
    return time_at_s(live, s) - time_at_s(ghost, s)


def sample_at_s(result, s_query):
    """Interpolate telemetry (and scalar wear) at centerline station s."""
    s = _profile_s(result)
    tel = result.telemetry or {}
    sq = float(s_query)
    if s.size:
        sq = float(np.clip(sq, float(s[0]), float(s[-1])))
    out = {"s": sq}
    for key in _SAMPLE_KEYS:
        val = tel.get(key)
        if val is None:
            continue
        arr = np.asarray(val, dtype=float)
        if arr.size == 0:
            continue
        if arr.ndim == 0 or arr.size == 1:
            out[key] = float(arr.reshape(-1)[0])
        elif s.size and arr.size == s.size:
            out[key] = float(np.interp(sq, s, arr))
        else:
            out[key] = float(arr.reshape(-1)[-1])
    return out


def format_delta(dt):
    """HUD string: '+0.23 s', '-0.12 s', or '—'."""
    if dt is None or not np.isfinite(dt):
        return "—"
    return f"{dt:+.2f} s"
