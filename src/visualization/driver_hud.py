"""
Driver HUD sampling: 4-corner loads and Δt vs a ghost lap.

Not in-car, not LiDAR, not TPMS. Δ is sim time at the same centerline
station s (track.s), so two lines on one track still compare.
Negative Δ means the live car reached that station first (ahead of ghost).
"""

from __future__ import annotations

import numpy as np

from src.visualization.lap_replay import (
    node_times, playback_clock, sector_layout, sector_times,
)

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


def _same_track(live, ghost):
    if live is None or ghost is None:
        return False
    return str(getattr(live, "track_name", "")) == str(getattr(ghost, "track_name", ""))


def sector_compare_rows(live, ghost, track, t_query=None):
    """
    Live vs ghost sector splits on the same track.

    Each row is name, live, ghost, delta, complete (floats or None).
    The last row is the lap. Δ is live − ghost (negative = ahead).
    Δ is only set for completed sectors. No ghost / other track → ghost
    and delta are None. t_query None (or ≤ 0) shows the finished lap.
    """
    if live is None or track is None:
        return []
    ds = np.asarray(live.profile["ds"], dtype=float)
    length = float(np.sum(ds)) if ds.size else float(getattr(track, "length", 1.0))
    sectors = sector_layout(track, length=length)
    live_dt, live_lap = sector_times(live.profile, sectors)
    ghost_dt = ghost_lap = None
    if _same_track(live, ghost):
        ghost_dt, ghost_lap = sector_times(ghost.profile, sectors)
        if len(ghost_dt) != len(live_dt):
            ghost_dt = ghost_lap = None

    if t_query is None or float(t_query) <= 1e-9:
        shown = list(live_dt)
        complete = [True] * len(live_dt)
    else:
        shown, _ = playback_clock(sectors, live_dt, t_query, live_lap)
        complete = [
            (shown[i] is not None) and abs(shown[i] - live_dt[i]) <= 1e-6
            for i in range(len(live_dt))
        ]

    rows = []
    for i, sec in enumerate(sectors):
        live_t = shown[i]
        ghost_t = None if ghost_dt is None else float(ghost_dt[i])
        delta = None
        if complete[i] and live_t is not None and ghost_t is not None:
            delta = float(live_t) - ghost_t
        rows.append({
            "name": sec["name"].split()[0],
            "live": None if live_t is None else float(live_t),
            "ghost": ghost_t,
            "delta": delta,
            "complete": bool(complete[i]),
        })
    live_shown_lap = live_lap
    if t_query is not None and float(t_query) > 1e-9:
        live_shown_lap = min(float(t_query), live_lap)
    lap_complete = t_query is None or float(t_query) <= 1e-9 or float(t_query) >= live_lap - 1e-6
    lap_delta = None
    if lap_complete and ghost_lap is not None:
        lap_delta = float(live_lap) - float(ghost_lap)
    rows.append({
        "name": "Lap",
        "live": float(live_shown_lap),
        "ghost": None if ghost_lap is None else float(ghost_lap),
        "delta": lap_delta,
        "complete": lap_complete,
    })
    return rows


def format_sector_table(rows):
    """Monospace HUD block: live / last / Δ."""
    if not rows:
        return "No sectors."
    lines = [f"{'':<4} {'live':>7} {'last':>7} {'Δ':>7}"]
    for row in rows:
        live = "   —  " if row["live"] is None else f"{row['live']:7.2f}"
        ghost = "   —  " if row["ghost"] is None else f"{row['ghost']:7.2f}"
        if row["delta"] is None:
            delta = "     —"
        else:
            delta = f"{row['delta']:+7.2f}"
        lines.append(f"{row['name']:<4} {live} {ghost} {delta}")
    return "\n".join(lines)


def path_heading(x, y):
    """Heading (rad) along a closed x,y polyline, +x = 0."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.arctan2(np.roll(y, -1) - y, np.roll(x, -1) - x)


def project_from_car(xw, yw, zw, x0, y0, z0, heading, eye_h=1.15, f=1.45, near=3.0):
    """
    Pinhole from a driver eye: heading along the path, looking level.

    Returns screen (u, v) with v=0 at the horizon, v<0 on the road, u>0
    to the driver's right (matplotlib +x). nan behind the near plane.
    """
    dx = np.asarray(xw, dtype=float) - float(x0)
    dy = np.asarray(yw, dtype=float) - float(y0)
    c = np.cos(float(heading))
    sn = np.sin(float(heading))
    fwd = c * dx + sn * dy
    # ISO +left; screen +u is right, so flip.
    lat_left = -sn * dx + c * dy
    up = np.asarray(zw, dtype=float) - float(z0) - float(eye_h)
    vis = fwd > float(near)
    den = np.maximum(fwd, float(near))
    u = np.where(vis, float(f) * (-lat_left) / den, np.nan)
    v = np.where(vis, float(f) * up / den, np.nan)
    return u, v


def _ahead_indices(s, s0, length, look_ahead):
    ds = (np.asarray(s, dtype=float) - float(s0)) % max(float(length), 1e-6)
    order = np.argsort(ds)
    keep = (ds[order] > 0.5) & (ds[order] < float(look_ahead))
    return order[keep]


def driver_view_frame(track, profile, x0, y0, heading, s0, look_ahead=90.0, z0=None):
    """
    Screen polylines for the road ahead: racing line and left/right bounds.

    Uses centerline chainage s, wrapping through start/finish.
    """
    s = np.asarray(profile["s"], dtype=float)
    length = float(np.sum(np.asarray(profile["ds"], dtype=float)))
    if length < 1.0:
        length = float(np.ptp(s) + 1.0) if s.size else 1.0
    keep = _ahead_indices(s, s0, length, look_ahead)
    z_line = np.asarray(profile.get("z", np.zeros_like(s)), dtype=float)
    if z0 is None:
        z0 = float(np.interp(float(s0), s, z_line)) if z_line.size else 0.0
    lu, lv = project_from_car(
        np.asarray(profile["x"])[keep], np.asarray(profile["y"])[keep], z_line[keep],
        x0, y0, z0, heading,
    )

    ts = np.asarray(track.s, dtype=float)
    tlen = float(getattr(track, "length", 0.0) or length)
    tkeep = _ahead_indices(ts, s0, tlen, look_ahead)
    tz = np.asarray(getattr(track, "z", np.zeros_like(ts)), dtype=float)
    left_u, left_v = project_from_car(
        track.left_x[tkeep], track.left_y[tkeep], tz[tkeep],
        x0, y0, z0, heading,
    )
    right_u, right_v = project_from_car(
        track.right_x[tkeep], track.right_y[tkeep], tz[tkeep],
        x0, y0, z0, heading,
    )
    return {
        "line_u": lu, "line_v": lv,
        "left_u": left_u, "left_v": left_v,
        "right_u": right_u, "right_v": right_v,
    }
